"""Whole models of the new libraries, split: the split model (frontend -> backend) equals the stock model built from
the same config with the same weights. CPU, random init (the stock weights are copied into the split model), the
libraries' own configs from their installed ``.mim/configs``.

Compared: ``mode='tensor'`` outputs (the head's raw output) at several cut points, and, for classifiers, the
predictions. Pose estimators: flip test is off in the split model (run ledger D17), so the stock reference runs with
flip test off too."""
import copy
import importlib
import importlib.util
import os

import cfm_model_zoo.directory as directory   # first: the package warns if mmdet/mmseg are imported before it

import pytest
import torch
from mmengine.config import Config
from mmengine.registry import DefaultScope

from cfm_model_zoo.split_utils import NECK_CUT


def _cfg(package, rel):
    if importlib.util.find_spec(package) is None:
        pytest.skip(f'{package} is not installed')
    root = os.path.dirname(importlib.import_module(package).__file__)
    configs = os.path.join(root, '.mim', 'configs')
    if not os.path.isdir(configs):              # an editable install (mmaction2 here): the repo's own configs/
        configs = os.path.join(os.path.dirname(root), 'configs')
    return Config.fromfile(os.path.join(configs, rel))


def _stock(cfg, package):
    with DefaultScope.overwrite_default_scope(package):
        importlib.import_module(f'{package}.utils').register_all_modules(init_default_scope=False)
        from mmengine.registry import MODELS
        torch.manual_seed(0)
        model_cfg = copy.deepcopy(cfg.model)
        if cfg.get('data_preprocessor') is not None:   # as mmengine's Runner and mmpretrain's get_model build it
            model_cfg.setdefault('data_preprocessor', copy.deepcopy(cfg.data_preprocessor))
        return MODELS.build(model_cfg).eval()


def _split(cfg, package, cut, stock):
    model = directory._build_once(copy.deepcopy(cfg), None, cut, 'cpu', package).eval()
    missing, unexpected = model.load_state_dict(stock.state_dict(), strict=False)
    assert not unexpected and not [k for k in missing if not k.startswith('frontend_preprocessor')], (missing, unexpected)
    return model


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _images(n, h, w):
    return [torch.randint(0, 256, (3, h, w), dtype=torch.uint8, generator=torch.Generator().manual_seed(i))
            for i in range(n)]


# ------------------------------------------------------------------ mmpretrain: image classification
CLS_CASES = {
    'resnet18': ('resnet/resnet18_8xb32_in1k.py', (1, 2, 4)),
    'vit-b16': ('vision_transformer/vit-base-p16_64xb64_in1k-384px.py', (1, 6, 12)),
}


@pytest.mark.parametrize('name', list(CLS_CASES))
@torch.no_grad()
def test_classifier_split_equals_stock(name):
    rel, cuts = CLS_CASES[name]
    cfg = _cfg('mmpretrain', rel)
    if 'vit' in name:      # a 2-layer ViT at 384 px keeps the case fast; the structure is the config's
        cfg.model.backbone.arch = dict(embed_dims=64, num_layers=12, num_heads=2, feedforward_channels=128)
        cfg.model.head.in_channels = 64
    from mmpretrain.structures import DataSample
    size = cfg.model.backbone.get('img_size', 224)
    data = {'inputs': _images(2, size, size), 'data_samples': [DataSample() for _ in range(2)]}
    stock = _stock(cfg, 'mmpretrain')
    pre = stock.data_preprocessor(copy.deepcopy(data), False)
    ref_tensor = stock(pre['inputs'], mode='tensor')
    ref_pred = stock(pre['inputs'], pre['data_samples'], mode='predict')
    for cut in (0,) + cuts:
        model = _split(cfg, 'mmpretrain', cut, stock)
        front = model.feature_frontend(copy.deepcopy(data))
        assert _same(model.backend(front, mode='raw'), ref_tensor), f'cut {cut}'
        preds = model.backend(front, mode='inference')
        for p, r in zip(preds, ref_pred):
            assert torch.equal(p.pred_score, r.pred_score), f'cut {cut}'



def test_a_top_level_data_preprocessor_reaches_the_split_model():
    """mmpretrain zoo configs keep the preprocessor at the config's top level; the split model must get it, as
    mmengine's Runner and mmpretrain's get_model give it to the stock model (2026-11-27: it was dropped)."""
    cfg = _cfg('mmpretrain', CLS_CASES['resnet18'][0])
    assert 'data_preprocessor' not in cfg.model and cfg.data_preprocessor.get('mean')
    model = directory._build_once(copy.deepcopy(cfg), None, 1, 'cpu', 'mmpretrain')
    pre = model.frontend_preprocessor
    assert pre.mean is not None and torch.allclose(pre.mean.flatten(), torch.tensor(cfg.data_preprocessor.mean))
    assert pre.std is not None and torch.allclose(pre.std.flatten(), torch.tensor(cfg.data_preprocessor.std))
    assert model.cfg.model.data_preprocessor.mean == cfg.data_preprocessor.mean    # the saved config rebuilds the same
    assert 'data_preprocessor' not in cfg.model                                    # the caller's config is unchanged

def test_classifier_extract_feat_keeps_its_stage_argument():
    """ImageClassifier.extract_feat(inputs, stage=...) is public API (feature extraction): the split model keeps it."""
    cfg = _cfg('mmpretrain', CLS_CASES['resnet18'][0])
    stock = _stock(cfg, 'mmpretrain')
    model = _split(cfg, 'mmpretrain', 2, stock)
    data = {'inputs': _images(1, 224, 224)}
    with torch.no_grad():
        x = stock.data_preprocessor(copy.deepcopy(data), False)['inputs']
        front = model.feature_frontend(copy.deepcopy(data))['inputs']
        for stage in ('backbone', 'neck', 'pre_logits'):
            assert _same(model.extract_feat(front, stage=stage), stock.extract_feat(x, stage=stage)), stage


# ------------------------------------------------------------------ mmpose: top-down pose estimation
POSE_CASES = {
    'res50': ('body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py', (1, 2, 4)),
    'hrnet-w32': ('body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py', (1, 2, 4)),
    'vitpose-b': ('body_2d_keypoint/topdown_heatmap/coco/td-hm_ViTPose-base_8xb64-210e_coco-256x192.py', (1, 6, 12)),
}


@pytest.mark.parametrize('name', list(POSE_CASES))
@torch.no_grad()
def test_topdown_pose_split_equals_stock(name):
    rel, cuts = POSE_CASES[name]
    cfg = _cfg('mmpose', rel)
    if 'vitpose' in name:   # mmpretrain's ViT (scope mmpretrain): narrow it to keep the case fast
        _cfg('mmpretrain', CLS_CASES['vit-b16'][0])
        cfg.model.backbone.arch = dict(embed_dims=64, num_layers=12, num_heads=2, feedforward_channels=128)
        cfg.model.head.in_channels = 64
        cfg.model.backbone.pop('init_cfg', None)
    cfg.model.backbone.pop('init_cfg', None)
    cfg.model.test_cfg.flip_test = False            # run ledger D17
    from mmpose.structures import PoseDataSample
    h, w = cfg.codec.input_size[1], cfg.codec.input_size[0]
    data = {'inputs': _images(2, h, w), 'data_samples': [PoseDataSample() for _ in range(2)]}
    stock = _stock(cfg, 'mmpose')
    pre = stock.data_preprocessor(copy.deepcopy(data), False)
    ref = stock(pre['inputs'], pre['data_samples'], mode='tensor')
    for cut in (0,) + cuts:
        model = _split(cfg, 'mmpose', cut, stock)
        front = model.feature_frontend(copy.deepcopy(data))
        assert _same(model.backend(front, mode='raw'), ref), f'cut {cut}'


def test_split_pose_model_turns_flip_test_off_with_a_warning():
    cfg = _cfg('mmpose', POSE_CASES['res50'][0])
    cfg.model.backbone.pop('init_cfg', None)
    assert cfg.model.test_cfg.flip_test
    with pytest.warns(UserWarning, match='flip_test'):
        model = directory._build_once(copy.deepcopy(cfg), None, 2, 'cpu', 'mmpose')
    assert not model.test_cfg['flip_test']


@pytest.mark.parametrize('package, rel', [('mmpretrain', CLS_CASES['resnet18'][0]), ('mmpose', POSE_CASES['res50'][0])])
def test_tested_model_classes_build_without_the_untested_warning(package, rel, recwarn):
    cfg = _cfg(package, rel)
    cfg.model.backbone.pop('init_cfg', None)
    directory._build_once(copy.deepcopy(cfg), None, 1, 'cpu', package)
    assert not [w for w in recwarn if 'SUPPORTED_MODELS' in str(w.message)]


# ------------------------------------------------------------------ mmaction2: action recognition
REC_CASES = {   # name -> (config, cuts, preprocessed input shape after the batch dim)
    'tsn-r50': ('recognition/tsn/tsn_imagenet-pretrained-r50_8xb32-1x1x3-100e_kinetics400-rgb.py', (1, 2, 4),
                (3, 3, 64, 64)),                                   # (segments, C, H, W): Recognizer2D
    'tsm-r50': ('recognition/tsm/tsm_imagenet-pretrained-r50_8xb16-1x1x8-50e_kinetics400-rgb.py', (1, 3, 4),
                (8, 3, 64, 64)),                                   # 8 segments = the TSM shift's num_segments
    'slowonly-r50': ('recognition/slowonly/slowonly_r50_8xb16-4x16x1-256e_kinetics400-rgb.py', (1, 2, 4),
                     (1, 3, 4, 64, 64)),                           # (clips, C, T, H, W): Recognizer3D
}


@pytest.mark.parametrize('name', list(REC_CASES))
@torch.no_grad()
def test_recognizer_split_equals_stock(name):
    rel, cuts, shape = REC_CASES[name]
    cfg = _cfg('mmaction', rel)
    cfg.model.backbone.pop('pretrained', None)
    cfg.model.backbone.pop('init_cfg', None)
    cfg.model.pop('init_cfg', None)
    from mmaction.structures import ActionDataSample

    def samples():
        return [ActionDataSample().set_gt_label(torch.tensor([k])) for k in (3, 7)]

    torch.manual_seed(1)
    x = torch.randn(2, *shape)
    stock = _stock(cfg, 'mmaction')
    ref_tensor = stock(x, mode='tensor')
    ref_pred = stock(x, samples(), mode='predict')
    ref_loss = stock.parse_losses(stock(x, samples(), mode='loss'))[0]
    for cut in (0,) + cuts:
        model = _split(cfg, 'mmaction', cut, stock)
        front = model.feature_frontend(x)['inputs']
        assert _same(model.backend({'inputs': front, 'data_samples': samples()}, mode='raw'), ref_tensor), f'cut {cut}'
        preds = model.backend({'inputs': front, 'data_samples': samples()}, mode='inference')
        for p, r in zip(preds, ref_pred):
            assert torch.equal(p.pred_score, r.pred_score), f'cut {cut}'
        loss = model.backend({'inputs': front, 'data_samples': samples()}, mode='loss')[0]
        assert torch.equal(loss, ref_loss), f'cut {cut}'
        if cut:     # per-sample iteration hands back whole clips (clips x segments rows), not single frames
            items = list(front)
            assert len(items) == 2 and items[0].group == front.group == shape[0]


def test_a_recognizer_refuses_the_neck_cut_and_keeps_its_cut():
    """TSN has no neck, so its neck cut would be its last cut under another name: setting it raises and leaves the
    cut point as it was. (A recognizer WITH a neck still refuses it: the neck cut neither folds the clips nor runs the
    neck the recognizer's way.)"""
    rel = REC_CASES['tsn-r50'][0]
    cfg = _cfg('mmaction', rel)
    cfg.model.backbone.pop('pretrained', None)
    model = directory._build_once(copy.deepcopy(cfg), None, 1, 'cpu', 'mmaction')
    with pytest.raises(ValueError, match='has no neck'):
        model.cut_point = NECK_CUT
    assert model.cut_point == 1
