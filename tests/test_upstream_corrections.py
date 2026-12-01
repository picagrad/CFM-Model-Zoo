"""UPSTREAM_CORRECTIONS: a raw mim config name whose upstream config or weights link is wrong resolves to the
corrected files, with a UserWarning naming what was corrected. Other raw names resolve as before. CPU, no models,
no network (each case stays on source='local' or an explicit checkpoint)."""
import hashlib
import importlib.util
import os
import re
import warnings

import pytest
from mmengine.config import Config

from cfm_model_zoo import directory
from cfm_model_zoo.directory import SharedCheckpointUnavailable, UPSTREAM_CORRECTIONS

CONVNEXT = {'convnext-large_3rdparty_in21k': ('large', 1536), 'convnext-xlarge_3rdparty_in21k': ('xlarge', 2048)}
VIT_SMALL = 'vit-small-p16_videomaev2-vit-g-dist-k710-pre_16x4x1_kinetics-400'


def _needs(package):
    if importlib.util.find_spec(package) is None:
        pytest.skip(f'{package} is not installed')


def _corrections(record):
    return [w for w in record if issubclass(w.category, UserWarning) and 'upstream error corrected' in str(w.message)]


def _fake_checkpoint(tmp_path, name='given.pth'):
    path = tmp_path / name
    path.write_bytes(b'not a real checkpoint' * 100)
    return str(path)


@pytest.mark.parametrize('key', list(UPSTREAM_CORRECTIONS))
def test_every_correction_is_well_formed(key):
    package, mim_name = key
    entry = UPSTREAM_CORRECTIONS[key]
    assert entry['reason'] and ('local_config' in entry or 'shared_checkpoint' in entry)
    if 'local_config' in entry:
        assert os.path.isfile(entry['local_config'])
        assert Config.fromfile(entry['local_config']).default_scope == package
    if 'shared_checkpoint' in entry:
        spec = entry['shared_checkpoint']
        assert spec['url'].rsplit('/', 1)[-1] == spec['filename']
        assert spec['size'] and len(spec['sha256']) == 64
        hashed = re.search(r'-([0-9a-f]{8})(_\d{8})?\.pth$', spec['filename'])   # OpenMMLab's naming
        assert hashed and hashed.group(1) == spec['sha256'][:8]


@pytest.mark.parametrize('name', list(CONVNEXT))
def test_the_convnext_in21k_configs_carry_the_right_arch_and_head(name):
    arch, channels = CONVNEXT[name]
    cfg = Config.fromfile(UPSTREAM_CORRECTIONS[('mmpretrain', name)]['local_config'])
    assert (cfg.model.backbone.arch, cfg.model.head.in_channels) == (arch, channels)


@pytest.mark.parametrize('name', list(CONVNEXT))
def test_a_convnext_raw_name_with_an_explicit_checkpoint_gets_the_corrected_config_and_warns(tmp_path, name):
    _needs('mmpretrain')
    given = _fake_checkpoint(tmp_path)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        files = directory.resolve_model_files(name, source='local', package='mmpretrain',
                                              download_path=str(tmp_path / 'cache'), checkpoint=given)
    assert files == directory.ModelFiles('mmpretrain', UPSTREAM_CORRECTIONS[('mmpretrain', name)]['local_config'],
                                         given)
    [warning] = _corrections(record)
    assert '(config)' in str(warning.message) and name in str(warning.message)


def test_a_cached_corrected_checkpoint_is_used_and_both_corrections_are_named(tmp_path, monkeypatch):
    _needs('mmpretrain')
    name = 'convnext-large_3rdparty_in21k'
    cache = tmp_path / 'cache'
    cache.mkdir()
    data = b'x' * 200_000                                   # above the library's minimum checkpoint size
    (cache / 'fake.pth').write_bytes(data)
    entry = dict(UPSTREAM_CORRECTIONS[('mmpretrain', name)])
    entry['shared_checkpoint'] = directory._shared('fake.pth', url=None, size=len(data),
                                                   sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(UPSTREAM_CORRECTIONS, ('mmpretrain', name), entry)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        files = directory.resolve_model_files(name, source='local', package='mmpretrain', download_path=str(cache))
    assert files.checkpoint == str(cache / 'fake.pth') and files.config == entry['local_config']
    [warning] = _corrections(record)
    assert '(config and checkpoint)' in str(warning.message)


def test_a_missing_corrected_checkpoint_under_source_local_says_how_to_supply_it(tmp_path):
    _needs('mmpretrain')
    name = 'convnext-large_3rdparty_in21k'
    with pytest.raises(SharedCheckpointUnavailable) as error:
        directory.resolve_model_files(name, source='local', package='mmpretrain', download_path=str(tmp_path))
    text = str(error.value)
    assert "source='local' never downloads" in text and "package='mmpretrain'" in text
    assert UPSTREAM_CORRECTIONS[('mmpretrain', name)]['shared_checkpoint']['filename'] in text


def test_the_vit_small_raw_name_keeps_mims_config_and_an_explicit_checkpoint_is_not_a_correction(tmp_path):
    _needs('mmaction')
    try:
        directory.get_model_info(directory.module_full_name('mmaction'), configs=[VIT_SMALL],
                                 shown_fields=['config'], to_dict=True)
    except FileNotFoundError as error:    # an editable mmaction2 install has no model index where mim looks
        pytest.skip(f"mim cannot search mmaction2's model index here: {error}")
    given = _fake_checkpoint(tmp_path)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        files = directory.resolve_model_files(VIT_SMALL, source='local', package='mmaction',
                                              download_path=str(tmp_path / 'cache'), checkpoint=given)
    assert files.checkpoint == given and Config.fromfile(files.config).model.backbone.embed_dims == 384
    assert _corrections(record) == []          # the only correction is the checkpoint, and the caller gave one


def test_a_raw_name_without_a_correction_does_not_warn(tmp_path):
    _needs('mmpretrain')
    given = _fake_checkpoint(tmp_path)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        files = directory.resolve_model_files('convnext-base_3rdparty_in21k', source='local', package='mmpretrain',
                                              download_path=str(tmp_path / 'cache'), checkpoint=given)
    assert files.checkpoint == given and _corrections(record) == []


def test_upstream_corrections_false_uses_mims_files_as_they_are_and_does_not_warn(tmp_path):
    _needs('mmpretrain')
    given = _fake_checkpoint(tmp_path)
    name = 'convnext-large_3rdparty_in21k'
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        files = directory.resolve_model_files(name, source='local', package='mmpretrain', checkpoint=given,
                                              download_path=str(tmp_path / 'cache'), upstream_corrections=False)
    assert files.config != UPSTREAM_CORRECTIONS[('mmpretrain', name)]['local_config']
    assert Config.fromfile(files.config).model.backbone.arch == 'base'          # mim's config, upstream bug and all
    assert _corrections(record) == []


def test_the_correction_warning_says_how_to_turn_it_off(tmp_path):
    _needs('mmpretrain')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        directory.resolve_model_files('convnext-large_3rdparty_in21k', source='local', package='mmpretrain',
                                      checkpoint=_fake_checkpoint(tmp_path), download_path=str(tmp_path / 'cache'))
    [warning] = _corrections(record)
    assert 'upstream_corrections=False' in str(warning.message)
