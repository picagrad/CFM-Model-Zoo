"""The library's defaults, which model types build without the 'untested' warning, and the build message."""
import importlib
import importlib.util
import inspect

import pytest

from cfm_model_zoo import directory
from cfm_model_zoo import split_models as sm


def test_build_split_model_splits_after_the_first_stage_and_downloads_by_default():
    """Since 1.1.0: cut_point 0 does not split the network, so it is no longer the default; and almost every model's
    files come from mim, so source='mim' is."""
    params = inspect.signature(directory.build_split_model).parameters
    assert params['cut_point'].default == 1
    assert params['source'].default is None        # None means 'mim'; the legacy use_mim=True means 'mim' too
    assert inspect.signature(directory.resolve_model_files).parameters['source'].default == 'mim'


def test_every_model_type_named_as_tested_exists():
    """A misspelt dotted name would silently leave its model type with the 'untested' warning."""
    for name in sorted(sm.SUPPORTED_BY_NAME):
        module, _, cls = name.rpartition('.')
        package = module.split('.')[0]
        try:
            mod = importlib.import_module(module)
        except ImportError:
            if importlib.util.find_spec(package) is None:
                continue                            # that toolbox is not installed
            raise
        assert isinstance(getattr(mod, cls, None), type), name


def test_a_model_type_verified_in_the_table_builds_without_the_untested_warning(recwarn):
    pytest.importorskip('mmdet')
    from mmdet.models.detectors import TOOD
    sm.get_split_class(TOOD, 'mmdet')
    assert not [w for w in recwarn if 'untested' in str(w.message)]


def test_a_model_type_not_verified_still_warns():
    pytest.importorskip('mmdet')
    from mmdet.models.detectors import HybridTaskCascade
    with pytest.warns(UserWarning, match='untested'):
        sm.get_split_class(HybridTaskCascade, 'mmdet')


def test_a_split_class_built_without_a_cut_point_splits_after_the_first_stage():
    """The Split classes' own default matches build_split_model's (a config built through the registry without
    cut_point)."""
    pytest.importorskip('mmdet')
    from mmdet.models.detectors import FasterRCNN
    params = inspect.signature(sm.get_split_class(FasterRCNN, 'mmdet').__init__).parameters
    assert params['cut_point'].default == 1


def test_the_build_message_is_logged_and_can_be_silenced():
    """build_split_model announces the build on the 'cfm_model_zoo' logger (shown at INFO by default), not with
    print, so logging.getLogger('cfm_model_zoo').setLevel(logging.WARNING) silences it."""
    import logging
    seen = []

    class Keep(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    log = logging.getLogger('cfm_model_zoo')
    keep, level = Keep(), log.level
    log.addHandler(keep)
    try:
        assert log.isEnabledFor(logging.INFO) and not log.isEnabledFor(logging.DEBUG)
        # pytest's own logging setup holds the root at WARNING, which the library follows by default (the subprocess
        # test below checks that); a level set on the library's logger decides instead, as for any caller
        log.setLevel(logging.INFO)
        with pytest.raises(Exception):
            directory.build_split_model('NoSuchModelAnywhere', source='local')
        assert seen == ['Building model of type NoSuchModelAnywhere and splitting at cut_point 1']
        seen.clear()
        log.setLevel(logging.WARNING)
        with pytest.raises(Exception):
            directory.build_split_model('NoSuchModelAnywhere', source='local')
        assert seen == []
    finally:
        log.removeHandler(keep)
        log.setLevel(level)


def test_the_build_message_prints_once_and_defers_to_a_logging_setup(tmp_path):
    """Printed by the library's own handler while the root logger has none; once the caller sets up logging, the
    record reaches the root logger and the library's handler stays quiet, so nothing prints twice."""
    import subprocess
    import sys
    code = ("import logging, sys\n"
            "from cfm_model_zoo import directory\n"
            "if sys.argv[1] == 'configured':\n"
            "    logging.basicConfig(level=logging.INFO, format='ROOT %(message)s')\n"
            "if sys.argv[1] in ('warning', 'warning-but-library-info'):\n"
            "    logging.basicConfig(level=logging.WARNING, format='ROOT %(message)s')\n"
            "if sys.argv[1] == 'warning-but-library-info':\n"
            "    logging.getLogger('cfm_model_zoo').setLevel(logging.INFO)\n"
            "try:\n"
            "    directory.build_split_model('NoSuchModelAnywhere', source='local')\n"
            "except Exception:\n"
            "    pass\n")
    msg = 'Building model of type NoSuchModelAnywhere and splitting at cut_point 1'
    for mode, expected in (('bare', [msg]), ('configured', ['ROOT ' + msg]),
                           ('warning', []),                                   # the root's level applies
                           ('warning-but-library-info', ['ROOT ' + msg])):    # unless the caller sets the library's
        import os
        import pathlib
        import cfm_model_zoo
        env = {**os.environ, 'PYTHONPATH': str(pathlib.Path(cfm_model_zoo.__file__).resolve().parents[1])}
        r = subprocess.run([sys.executable, '-c', code, mode], capture_output=True, text=True, cwd=tmp_path, env=env)
        lines = [line for line in r.stderr.splitlines() if 'Building model of type' in line]
        assert lines == expected, (mode, r.stderr[-2000:])


@pytest.mark.parametrize('use_mim, source, expected', [(None, None, 'mim'), (True, None, 'mim'), (False, None, 'local'),
                                                        (None, 'local', 'local'), (False, 'mim', 'mim')])
def test_the_legacy_use_mim_false_still_means_local_files(monkeypatch, use_mim, source, expected):
    """1.0.0 and earlier: use_mim=False (the old default) meant local files only. The default became 'mim' in 1.1.0,
    but an explicit use_mim=False keeps its meaning."""
    seen = []

    def stop(model_type, source, **kwargs):
        seen.append(source)
        raise RuntimeError('stop')

    monkeypatch.setattr(directory, 'resolve_model_files', stop)
    kwargs = {k: v for k, v in (('use_mim', use_mim), ('source', source)) if v is not None}
    with pytest.raises(RuntimeError, match='stop'):
        directory.build_split_model('MMDetSplitFasterRCNNR50', **kwargs)
    assert seen == [expected]
