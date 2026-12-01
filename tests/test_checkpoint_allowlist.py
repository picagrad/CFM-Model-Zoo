"""The checkpoint allowlist: build_split_model(..., allowlist=...). None (the default) allows only torch's own
weights_only list; 'defaults' allows the library's TORCH_LOAD_SAFE_GLOBALS (what OpenMMLab's released
checkpoints need); a list allows its entries, and may name 'defaults' among them. The entries are allowed only
while the library loads, and the error for a file that needs more names what it needs. CPU, no models."""
import collections
import pickle

import numpy as np
import pytest
import torch

import cfm_model_zoo
from cfm_model_zoo import directory
from cfm_model_zoo.directory import CheckpointGlobalsNotAllowed


def _save(tmp_path, obj, name, legacy=False):
    path = str(tmp_path / name)
    torch.save(obj, path, _use_new_zipfile_serialization=not legacy)
    return path


def _load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def test_resolve_none_allows_nothing_extra():
    assert directory._resolve_allowlist(None) == []


def test_resolve_defaults_is_the_library_list():
    assert directory._resolve_allowlist('defaults') == list(cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS)


def test_resolve_a_list_keeps_its_entries_and_expands_defaults_in_place():
    assert directory._resolve_allowlist([bytes]) == [bytes]
    assert directory._resolve_allowlist(['defaults', bytes]) == list(cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS) + [bytes]


@pytest.mark.parametrize('bad', ['everything', ['defualts'], 3, [None]])
def test_resolve_rejects_anything_else(bad):
    with pytest.raises((ValueError, TypeError)):
        directory._resolve_allowlist(bad)


def test_the_defaults_cover_the_four_globals_found_in_the_v2_sweep():
    """bytes (mmpose RTMPose / HRNet), typing.OrderedDict (mmpretrain EfficientFormer), MessageHub (mmpretrain CAE),
    all in torch's legacy file format; HistoryBuffer and the NumPy entries were there before."""
    names = {g[1] if isinstance(g, tuple) else f'{g.__module__}.{g.__qualname__}'
             for g in cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS}
    assert {'builtins.bytes', 'typing.OrderedDict', 'mmengine.logging.message_hub.MessageHub'} <= names


def test_numpy_checkpoint_needs_the_defaults(tmp_path):
    path = _save(tmp_path, {'meta': {'a': np.arange(3)}}, 'np.pth')
    with directory._checkpoint_safe_globals(directory._resolve_allowlist(None)):
        with pytest.raises(pickle.UnpicklingError):
            _load(path)
    with directory._checkpoint_safe_globals(directory._resolve_allowlist('defaults')):
        assert _load(path)['meta']['a'].tolist() == [0, 1, 2]


def test_entries_are_removed_on_exit_and_the_callers_own_are_kept():
    torch.serialization.add_safe_globals([bytes])
    try:
        before = set(torch.serialization.get_safe_globals())
        with directory._checkpoint_safe_globals(directory._resolve_allowlist('defaults')):
            pass
        assert set(torch.serialization.get_safe_globals()) == before
    finally:
        torch.serialization.clear_safe_globals()


def _assert_lists_the_defaults(message):
    """Wherever the error suggests 'defaults', it spells out every entry that allows."""
    assert "'defaults' allows exactly: " in message
    for g in cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS:
        assert directory._global_name(g) in message


class _NotAllowed:
    """A class no allowlist names: a checkpoint holding one fails under every allowlist but its own."""

    def __init__(self, v=1):
        self.v = v


def test_the_error_names_the_first_global_of_a_legacy_file_and_points_at_defaults_when_they_cover_it(tmp_path):
    # torch's own message for mmpose's legacy-format RTMPose checkpoints (2026-11-28), which name builtins.bytes
    path = _save(tmp_path, {'w': torch.zeros(1)}, 'legacy.pth', legacy=True)   # legacy: torch cannot scan it
    error = pickle.UnpicklingError(
        'Weights only load failed. ...\nWeightsUnpickler error: Unsupported global: GLOBAL builtins.bytes was not '
        'an allowed global by default. Please use `torch.serialization.add_safe_globals([bytes])` ...')
    err = directory._globals_not_allowed(path, error, [])
    assert isinstance(err, CheckpointGlobalsNotAllowed)
    assert err.unsafe_globals == ['builtins.bytes']
    assert 'at least builtins.bytes' in str(err) and 'maybe others' in str(err)
    assert "allowlist='defaults'" in str(err)
    _assert_lists_the_defaults(str(err))


def test_a_failure_under_the_default_says_the_default_changed_in_1_0_0_and_how_to_get_0_1_behaviour(tmp_path):
    # user 2026-11-30: allowlist=None stays the default; a failure under it carries a compatibility statement
    path = _save(tmp_path, {'w': torch.zeros(1)}, 'legacy.pth', legacy=True)
    error = pickle.UnpicklingError('WeightsUnpickler error: Unsupported global: GLOBAL builtins.bytes was not allowed.')
    text = str(directory._globals_not_allowed(path, error, []))
    assert directory.ALLOWLIST_COMPATIBILITY in text
    assert '1.0.0' in text and '0.1.x' in text and "allowlist='defaults'" in directory.ALLOWLIST_COMPATIBILITY
    # an allowlist the caller passed is not the default: no statement about the default
    with_list = str(directory._globals_not_allowed(path, error, directory._resolve_allowlist('defaults')))
    assert directory.ALLOWLIST_COMPATIBILITY not in with_list


def test_the_error_suggests_a_list_for_a_global_outside_the_defaults(tmp_path):
    path = _save(tmp_path, {'m': _NotAllowed()}, 'legacy_marker.pth', legacy=True)
    entries = directory._resolve_allowlist('defaults')
    with directory._checkpoint_safe_globals(entries):
        with pytest.raises(pickle.UnpicklingError) as e:
            _load(path)
        err = directory._globals_not_allowed(path, e.value, entries)
    name = f'{__name__}._NotAllowed'
    assert err.unsafe_globals == [name]
    assert f"allowlist=['defaults', {name}]" in str(err)
    assert 'and maybe others' in str(err)
    assert "pass allowlist='defaults'" not in str(err)
    _assert_lists_the_defaults(str(err))


def test_the_error_lists_every_global_of_a_zip_file(tmp_path):
    path = _save(tmp_path, {'m': _NotAllowed()}, 'zip_marker.pth')
    with directory._checkpoint_safe_globals([]):
        with pytest.raises(pickle.UnpicklingError) as e:
            _load(path)
        err = directory._globals_not_allowed(path, e.value, [])
    assert err.unsafe_globals == [f'{__name__}._NotAllowed']
    assert 'needs these globals' in str(err)
    assert f"allowlist=['defaults', {__name__}._NotAllowed]" in str(err)   # suggested with no allowlist passed


def test_a_list_allowlist_loads_what_it_names(tmp_path):
    path = _save(tmp_path, {'m': _NotAllowed(7)}, 'zip_marker_ok.pth')
    with directory._checkpoint_safe_globals(directory._resolve_allowlist([_NotAllowed])):
        assert _load(path)['m'].v == 7


def test_allowlist_and_trust_checkpoint_together_are_refused():
    with pytest.raises(ValueError, match='allowlist'):
        directory._build_once(None, 'x.pth', 0, 'cpu', 'mmdet', trust_checkpoint=True, allowlist='defaults')
