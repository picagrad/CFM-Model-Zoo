"""The neck cut (cut_point == NECK_CUT): the frontend runs the whole backbone AND the neck, the backend resumes
at the head. Ported from the dev repo's tests/test_neck_cut.py (and its per-image-loss case) to the library's
``backend(data, mode=...)`` API. CPU, random-init models built from mmdet's own configs (no checkpoints).

Reference for every check: the same model object at cut_point=0, whose backend runs the (verified) split
backbone from the start plus the neck -- i.e. the stock extract_feat. The cut is flipped on one object, so
both arms share weights by construction."""
import copy
import os

import cfm_model_zoo.directory as directory   # first: the package warns if mmdet/mmseg are imported before it

import mmdet
import pytest
import torch
from mmdet.structures import DetDataSample
from mmengine.config import Config
from mmengine.structures import InstanceData

from cfm_model_zoo.split_utils import NECK_CUT, SplitNeckFeatures

MMDET_CFGS = os.path.join(os.path.dirname(mmdet.__file__), '.mim', 'configs')
CASES = {   # ResNet + FPN, Swin + FPN, ResNet + ChannelMapper (the DETR neck)
    'RetinaNet': os.path.join(MMDET_CFGS, 'retinanet', 'retinanet_r18_fpn_1x_coco.py'),
    'MaskRCNN': os.path.join(MMDET_CFGS, 'swin', 'mask-rcnn_swin-t-p4-w7_fpn_1x_coco.py'),
    'DDQDETRResNet': os.path.join(MMDET_CFGS, 'ddq', 'ddq-detr-4scale_r50_8xb2-12e_coco.py'),
}
H, W = 224, 320


def _sample():
    s = DetDataSample(metainfo=dict(img_shape=(H, W), ori_shape=(H, W), scale_factor=(1.0, 1.0),
                                    pad_shape=(H, W), batch_input_shape=(H, W)))
    s.gt_instances = InstanceData(bboxes=torch.tensor([[20., 30., 120., 150.]]), labels=torch.tensor([3]))
    return s


def _batch(n=2):
    images = [torch.randint(0, 256, (3, H, W), dtype=torch.uint8, generator=torch.Generator().manual_seed(i))
              for i in range(n)]
    return {'inputs': images, 'data_samples': [_sample() for _ in range(n)]}


def _build(name, cut_point):
    torch.manual_seed(0)
    return directory._build_once(Config.fromfile(CASES[name]), None, cut_point, 'cpu', 'mmdet')


@pytest.fixture(scope='module', params=list(CASES))
def model(request):
    return _build(request.param, NECK_CUT).eval()


def _at_cut(model, cut):
    model.cut_point = cut
    return model


@torch.no_grad()
def test_neck_cut_frontend_returns_the_stock_neck_outputs(model):
    neck = _at_cut(model, NECK_CUT).feature_frontend(_batch())['inputs']
    x = _at_cut(model, 0).feature_frontend(_batch())['inputs']
    expected = model.extract_feat(x)
    assert isinstance(neck, SplitNeckFeatures)
    assert len(neck.outs) == len(expected)
    for got, exp in zip(neck.outs, expected):
        assert torch.equal(got, exp)


@torch.no_grad()
def test_neck_cut_backend_skips_backbone_and_neck(model):
    neck = _at_cut(model, NECK_CUT).feature_frontend(_batch())['inputs']
    feats = model.extract_feat(neck)
    assert isinstance(feats, tuple)
    assert all(a is b for a, b in zip(feats, neck.outs))
    assert model.feature_backbone({'inputs': neck}) == feats   # feature_backbone has no backbone features left


@torch.no_grad()
def test_neck_cut_predictions_equal_the_full_model(model):
    got = _at_cut(model, NECK_CUT).backend(model.feature_frontend(_batch()), mode='inference')
    exp = _at_cut(model, 0).backend(model.feature_frontend(_batch()), mode='inference')
    def same(a, b):   # bit-equal, with NaN in the same places counted equal (random-init DDQ-DETR can emit NaN boxes)
        return a.shape == b.shape and bool(((a == b) | (a.isnan() & b.isnan())).all())

    for g, e in zip(got, exp):
        assert same(g.pred_instances.bboxes, e.pred_instances.bboxes)
        assert same(g.pred_instances.scores, e.pred_instances.scores)


def test_neck_features_iterate_per_image_not_per_level():
    outs = [torch.randn(3, 256, 8 >> k, 8 >> k) for k in range(4)]
    items = list(SplitNeckFeatures(outs=outs, device=torch.device('cpu')))
    assert len(items) == 3
    for i, item in enumerate(items):
        assert isinstance(item, SplitNeckFeatures)
        assert all(torch.equal(a, o[i:i + 1]) for a, o in zip(item.outs, outs))


def test_cut_point_setter_accepts_the_neck_cut_and_still_rejects_other_out_of_range_values():
    m = _build('RetinaNet', 1)
    m.cut_point = NECK_CUT
    assert m.cut_point == NECK_CUT
    n = m.backbone.num_split_stages
    for bad in (n + 1, NECK_CUT - 1, NECK_CUT + 1, -1):
        with pytest.raises(ValueError, match='NECK_CUT'):
            m.cut_point = bad
        assert m.cut_point == NECK_CUT, 'a rejected value leaves cut_point unchanged'


def _loss_sample(seed):
    """As the dev repo's per-image-loss test: two boxes with masks (Mask R-CNN needs them), no ignored ones."""
    from mmdet.structures.mask import BitmapMasks
    g = torch.Generator().manual_seed(seed)
    boxes = torch.tensor([[20., 30., 120., 150.], [150., 40., 300., 200.]])
    masks = torch.zeros(2, H, W, dtype=torch.uint8)
    for k, (x1, y1, x2, y2) in enumerate(boxes.int().tolist()):
        masks[k, y1:y2, x1:x2] = 1
    s = DetDataSample(metainfo=dict(img_shape=(H, W), ori_shape=(H, W), scale_factor=(1.0, 1.0),
                                    pad_shape=(H, W), batch_input_shape=(H, W)))
    s.gt_instances = InstanceData(bboxes=boxes, labels=torch.randint(0, 80, (2,), generator=g),
                                  masks=BitmapMasks(masks.numpy(), H, W))
    s.ignored_instances = InstanceData(bboxes=torch.zeros(0, 4))
    return s


@pytest.mark.parametrize('name', ['RetinaNet', 'MaskRCNN'])
@torch.no_grad()
def test_per_image_loss_at_the_neck_cut_equals_the_batched_loss_on_each_batch1_slice(name):
    """The dev repo's per-image-loss check (there at cuts 0, 1 and NECK_CUT) at the neck cut: each image's loss
    equals the batched loss on its batch-1 slice."""
    m = _build(name, NECK_CUT).eval()   # no drop-path / dropout: both passes see the same network
    images = [torch.randint(0, 256, (3, H, W), dtype=torch.uint8, generator=torch.Generator().manual_seed(i))
              for i in range(2)]
    front = m.feature_frontend({'inputs': images, 'data_samples': [_loss_sample(i) for i in range(2)]})
    torch.manual_seed(0)   # Mask R-CNN's RPN/RoI samplers draw randomly even in eval: both loops get one stream
    per_image = m.backend(copy.deepcopy(front), mode='loss', individual_losses=True)
    torch.manual_seed(0)
    expected = torch.stack([m.backend({'inputs': x, 'data_samples': [s]}, mode='loss')[0]
                            for x, s in zip(list(front['inputs']), copy.deepcopy(front['data_samples']))])
    assert per_image.shape == (2,)
    assert torch.equal(per_image, expected), (per_image, expected)
