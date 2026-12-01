"""The last cut (cut_point = backbone.num_split_stages) and the neck cut without a neck.

At the last cut nothing of the backbone is left to run after the cut, so the frontend hands over the backbone's own
output, exactly as its forward() returns it (post-processing included: Swin's per-output norm, not the raw tensor),
and the backend runs no backbone. A model without a neck therefore refuses the neck cut: it would be the same cut
under another name. CPU, random init, no checkpoints."""
import os
import types

import cfm_model_zoo.directory as directory   # first: the package warns if mmdet/mmseg are imported before it

import mmdet
import pytest
import torch
from mmengine.config import Config

from cfm_model_zoo import split_backbones as sb
from cfm_model_zoo.split_utils import (NECK_CUT, SplitBackboneFeatures, SplitResNetFeatures,
                                       _extract_feat_from_split, _feature_frontend)

from test_split_backbones import _SAME_FORWARD_CASES, _VERIFIED_CASES, _mmdet_resnext, _mmdet_swin, _num_cuts

CPU = torch.device('cpu')


def _stub(backbone, cut, neck=None):
    return types.SimpleNamespace(backbone=backbone, cut_point=cut, with_neck=neck is not None, neck=neck)


def _same(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and torch.equal(a, b)
    return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize('make', _VERIFIED_CASES + [_mmdet_resnext] + _SAME_FORWARD_CASES,
                         ids=lambda m: m.__name__)
def test_the_last_cut_hands_over_the_whole_forward_and_the_backend_runs_no_backbone(make):
    torch.manual_seed(0)
    bb = make()
    bb.eval()
    x = torch.randn(1, 3, 128, 160)
    with torch.no_grad():
        full = bb(x)
        sb.split_backbone_in_place(bb)
        n = _num_cuts(bb)
        front = _feature_frontend(_stub(bb, n), x)['inputs']
        assert isinstance(front, SplitBackboneFeatures)
        assert _same(front.backbone_output(), full)
        bb.forward = None            # the backend must not run the backbone: calling it now would raise
        assert _same(_extract_feat_from_split(_stub(bb, n), front, use_neck=False), full)


def test_swin_at_the_last_cut_hands_over_its_normed_last_output_not_the_raw_tensor():
    bb = _mmdet_swin()
    bb.eval()
    x = torch.randn(1, 3, 128, 160)
    with torch.no_grad():
        sb.split_backbone_in_place(bb)
        raw = bb.split_forward(x, output_layer=3)[1][-1]           # the old last cut: the stage-4 tensor before norm3
        front = _feature_frontend(_stub(bb, 4), x)['inputs']
        assert torch.equal(front.outs[-1], bb(x)[-1])              # forward()'s last output: norm3 applied
        assert front.outs[-1].shape != raw.shape or not torch.equal(front.outs[-1], raw)


def test_the_last_cut_runs_the_neck_in_the_backend():
    bb = _mmdet_swin()
    bb.eval()
    neck = lambda feats: tuple(f * 2 for f in feats)               # noqa: E731
    x = torch.randn(1, 3, 128, 160)
    with torch.no_grad():
        full = bb(x)
        sb.split_backbone_in_place(bb)
        front = _feature_frontend(_stub(bb, 4, neck), x)['inputs']
        got = _extract_feat_from_split(_stub(bb, 4, neck), front, use_neck=True)
    assert _same(got, neck(full))


def test_the_last_cut_refuses_another_container():
    bb = _mmdet_swin()
    sb.split_backbone_in_place(bb)
    wrong = SplitResNetFeatures(outs=[torch.zeros(1, 8, 4, 4)], device=CPU)
    with pytest.raises(TypeError, match='SplitBackboneFeatures'):
        _extract_feat_from_split(_stub(bb, 4), wrong, use_neck=False)


@pytest.mark.parametrize('output, form', [(torch.zeros(6, 3), 'tensor'), ((torch.zeros(6, 3),), 'tuple'),
                                          ([torch.zeros(6, 3), torch.zeros(6, 2)], 'list')])
def test_backbone_features_keep_the_forward_form_and_iterate_per_sample(output, form):
    feats = SplitBackboneFeatures.of(output, CPU, group=3)
    assert feats.form == form and _same(feats.backbone_output(), output)
    items = list(feats)
    assert len(items) == 2
    for i, item in enumerate(items):
        assert item.form == form and item.group == 3
        first = item.backbone_output() if form == 'tensor' else item.backbone_output()[0]
        whole = output if form == 'tensor' else output[0]
        assert torch.equal(first, whole[3 * i:3 * (i + 1)])


MMDET_CFGS = os.path.join(os.path.dirname(mmdet.__file__), '.mim', 'configs')
_M2F_R50 = os.path.join(MMDET_CFGS, 'mask2former', 'mask2former_r50_8xb2-lsj-50e_coco.py')
_M2F_SWIN = os.path.join(MMDET_CFGS, 'mask2former', 'mask2former_swin-t-p4-w7-224_8xb2-lsj-50e_coco.py')
_RETINANET = os.path.join(MMDET_CFGS, 'retinanet', 'retinanet_r18_fpn_1x_coco.py')


def _build(path, cut_point=1):
    torch.manual_seed(0)
    return directory._build_once(Config.fromfile(path), None, cut_point, 'cpu', 'mmdet')


@pytest.mark.parametrize('path', [_M2F_R50, _M2F_SWIN], ids=['Mask2Former-R50', 'Mask2Former-SwinT'])
def test_a_model_without_a_neck_refuses_the_neck_cut_and_names_its_last_cut(path):
    m = _build(path)
    assert not m.with_neck
    n = m.backbone.num_split_stages
    with pytest.raises(ValueError, match=f'has no neck.*cut_point={n}'):
        m.cut_point = NECK_CUT
    assert m.cut_point == 1
    with pytest.raises(ValueError, match='has no neck'):
        _build(path, NECK_CUT)


def test_a_model_with_a_neck_takes_the_neck_cut():
    m = _build(_RETINANET)
    m.cut_point = NECK_CUT
    assert m.cut_point == NECK_CUT
