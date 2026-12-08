"""freeze_stochastic: dropout, drop-path and drop-block layers stay in eval mode through .train(); the frontend still
applies the preprocessor's batch augments in training mode. CPU, random-init models built from MMDetection's own configs."""
import os

import cfm_model_zoo.directory as directory   # first: the package warns if mmdet is imported before it

import mmdet
import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.config import Config
from mmengine.structures import InstanceData
from torch import nn

from cfm_model_zoo.split_utils import _is_stochastic_layer, freeze_stochastic_layers

MMDET_CFGS = os.path.join(os.path.dirname(mmdet.__file__), '.mim', 'configs')
SWIN = os.path.join(MMDET_CFGS, 'swin', 'mask-rcnn_swin-t-p4-w7_fpn_1x_coco.py')     # drop_path_rate=0.2
RETINA = os.path.join(MMDET_CFGS, 'retinanet', 'retinanet_r18_fpn_1x_coco.py')
H, W = 224, 320


def _build(path, cut_point):
    torch.manual_seed(0)
    return directory._build_once(Config.fromfile(path), None, cut_point, 'cpu', 'mmdet')


def _batch(n=2):
    images = [torch.randint(0, 256, (3, H, W), dtype=torch.uint8, generator=torch.Generator().manual_seed(i))
              for i in range(n)]
    samples = [DetDataSample(metainfo=dict(img_shape=(H, W), ori_shape=(H, W), scale_factor=(1.0, 1.0)))
               for _ in range(n)]
    for s in samples:   # a training-mode preprocessor reads the ground truth
        s.gt_instances = InstanceData(bboxes=torch.tensor([[20., 30., 120., 150.]]), labels=torch.tensor([3]))
    return {'inputs': images, 'data_samples': samples}


@pytest.fixture(scope='module')
def swin():
    return _build(SWIN, 2)


def _stochastic(model):
    return [m for m in model.modules() if _is_stochastic_layer(m)]


def test_the_swin_model_has_stochastic_layers_to_freeze(swin):
    names = {type(m).__name__ for m in _stochastic(swin)}
    assert 'DropPath' in names and 'Dropout' in names, names


def test_off_by_default_so_train_reaches_every_stochastic_layer(swin):
    assert swin.freeze_stochastic is False
    swin.train()
    try:
        assert all(m.training for m in _stochastic(swin))
    finally:
        swin.eval()


def test_on_they_stay_in_eval_through_every_train_call_and_nothing_else_changes(swin):
    swin.freeze_stochastic = True
    try:
        for _ in range(2):
            swin.train()
            assert not any(m.training for m in _stochastic(swin))
            others = [m for m in swin.modules() if not _is_stochastic_layer(m)]
            assert all(m.training for m in others)        # norms included: that is freeze_norms' job
            swin.eval()
    finally:
        swin.freeze_stochastic = False
        swin.eval()


@torch.no_grad()
def test_on_the_frontend_in_train_mode_is_deterministic(swin):
    """Drop-path sits in the Swin stages before the cut: without the freeze two frontend runs differ."""
    swin.freeze_norms = True
    data = _batch()
    try:
        swin.train()
        a, b = (swin.feature_frontend(data)['inputs'].outs[-1] for _ in range(2))
        assert not torch.equal(a, b)
        swin.freeze_stochastic = True
        swin.train()
        a, b = (swin.feature_frontend(data)['inputs'].outs[-1] for _ in range(2))
        assert torch.equal(a, b)
    finally:
        swin.freeze_stochastic = swin.freeze_norms = False
        swin.eval()


def test_freeze_stochastic_layers_catches_the_named_types():
    class DropPath(nn.Module):        # matched by name, as MMCV's and timm's are
        pass

    class MyDropout(nn.Dropout2d):    # matched by type
        pass

    model = nn.Sequential(DropPath(), MyDropout(), nn.Conv2d(1, 1, 1)).train()
    freeze_stochastic_layers(model)
    assert [m.training for m in model] == [False, False, True]


@torch.no_grad()
def test_torchs_attention_dropout_is_frozen_too():
    """nn.MultiheadAttention applies its dropout as a function on self.training (MMCV's MultiheadAttention wraps
    one: the DETR family, the Mask2Former / MaskFormer heads), so the module itself must be put in eval mode."""
    torch.manual_seed(0)
    attn = nn.MultiheadAttention(16, 2, dropout=0.5).train()
    q = torch.randn(5, 2, 16)
    assert not torch.equal(attn(q, q, q)[0], attn(q, q, q)[0])
    model = nn.Sequential(attn).train()
    freeze_stochastic_layers(model)
    assert not attn.training
    assert torch.equal(attn(q, q, q)[0], attn(q, q, q)[0])


class _Recorder(nn.Module):
    """A batch augment that only counts its calls."""
    calls = 0

    def forward(self, inputs, data_samples):
        _Recorder.calls += 1
        return inputs, data_samples


@torch.no_grad()
def test_on_the_frontend_still_applies_the_preprocessors_batch_augments():
    model = _build(RETINA, 1)
    augments = nn.ModuleList([_Recorder()])
    model.frontend_preprocessor.batch_augments = augments
    model.freeze_norms = True
    model.train()
    _Recorder.calls = 0
    model.feature_frontend(_batch())
    assert _Recorder.calls == 1                     # off: a training frontend applies them, as stock does
    model.freeze_stochastic = True
    model.train()
    model.feature_frontend(_batch())
    assert _Recorder.calls == 2                     # on: still applied (augmentation is wanted in training, user 2026-12-04)
