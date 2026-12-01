"""Released weights, through the library's own resolver: build_split_model(<mim config name>, package=...,
source='mim') against the stock model built from the same config and checkpoint, on CPU. Downloads the
checkpoints (once, into the library's cache), so it runs only with CFM_ZOO_NETWORK_TESTS=1."""
import copy
import importlib
import importlib.util
import os

import cfm_model_zoo.directory as directory   # first: the package warns if mmdet/mmseg are imported before it

import pytest
import torch
from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmengine.runner import load_checkpoint

pytestmark = pytest.mark.skipif(os.environ.get('CFM_ZOO_NETWORK_TESTS') != '1',
                                reason='downloads released checkpoints: set CFM_ZOO_NETWORK_TESTS=1')

CASES = {   # mim config name -> (package, cuts)
    'resnet18_8xb32_in1k': ('mmpretrain', (1, 2, 3, 4)),
    'td-hm_hrnet-w32_8xb64-210e_coco-256x192': ('mmpose', (1, 2, 3, 4)),
}


def _stock(files, package):
    if importlib.util.find_spec(package) is None:
        pytest.skip(f'{package} is not installed')
    cfg = Config.fromfile(files.config)
    with DefaultScope.overwrite_default_scope(package):
        importlib.import_module(f'{package}.utils').register_all_modules(init_default_scope=False)
        from mmengine.registry import MODELS
        model_cfg = copy.deepcopy(cfg.model)
        if cfg.get('data_preprocessor') is not None:   # as mmengine's Runner and mmpretrain's get_model build it
            model_cfg.setdefault('data_preprocessor', copy.deepcopy(cfg.data_preprocessor))
        model = MODELS.build(model_cfg)
    with directory._checkpoint_safe_globals(directory._resolve_allowlist('defaults')):   # as allowlist='defaults'
        load_checkpoint(model, files.checkpoint, map_location='cpu')
    if isinstance(getattr(model, 'test_cfg', None), dict):
        model.test_cfg['flip_test'] = False          # the split model predicts without it (run ledger D17)
    return cfg, model.eval()


def _images(n, h, w):
    return [torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=torch.Generator().manual_seed(i))
            for i in range(n)]


@pytest.mark.parametrize('name', list(CASES))
@torch.no_grad()
def test_released_checkpoint_split_equals_stock(name):
    package, cuts = CASES[name]
    files = directory.resolve_model_files(name, source='mim', package=package)
    cfg, stock = _stock(files, package)
    if package == 'mmpretrain':
        from mmpretrain.structures import DataSample as Sample
        h = w = 224
    else:
        from mmpose.structures import PoseDataSample as Sample
        w, h = cfg.codec.input_size
    data = {'inputs': _images(2, h, w), 'data_samples': [Sample() for _ in range(2)]}
    pre = stock.data_preprocessor(copy.deepcopy(data), False)
    ref = stock(pre['inputs'], pre['data_samples'], mode='tensor')
    for cut in (0,) + cuts:
        model = directory.build_split_model(name, cut_point=cut, package=package, source='mim',
                                            allowlist='defaults').eval()
        got = model.backend(model.feature_frontend(copy.deepcopy(data)), mode='raw')
        got, exp = (got, ref) if isinstance(ref, torch.Tensor) else (got[0], ref[0])
        assert torch.equal(got, exp), f'cut {cut}: max abs diff {(got - exp).abs().max()}'
