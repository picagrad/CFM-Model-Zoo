"""dummy_pipeline: images alone become a batch that a split model of every toolbox runs on (no resizing, no ground
truth). CPU, random-init models built from the toolboxes' own configs, at a size no config uses."""
import copy
import importlib
import importlib.util
import os

import cfm_model_zoo.directory as directory   # first: the package warns if mmdet/mmseg are imported before it

import numpy as np
import pytest
import torch
from mmengine.config import Config

from cfm_model_zoo.split_utils import dummy_pipeline

H, W = 96, 128
CASES = {   # toolbox -> (config, the prediction's class)
    'mmdet': ('retinanet/retinanet_r18_fpn_1x_coco.py', 'DetDataSample'),
    'mmseg': ('segformer/segformer_mit-b0_8xb2-160k_ade20k-512x512.py', 'SegDataSample'),
    'mmpretrain': ('resnet/resnet18_8xb32_in1k.py', 'DataSample'),
    'mmpose': ('body_2d_keypoint/topdown_heatmap/coco/td-hm_res50_8xb64-210e_coco-256x192.py', 'PoseDataSample'),
    'mmaction-2d': ('recognition/tsn/tsn_imagenet-pretrained-r50_8xb32-1x1x3-100e_kinetics400-rgb.py',
                    'ActionDataSample'),
    'mmaction-3d': ('recognition/slowonly/slowonly_r50_8xb16-4x16x1-256e_kinetics400-rgb.py', 'ActionDataSample'),
}


def _build(case, cut_point=1):
    package = case.split('-')[0]
    if importlib.util.find_spec(package) is None:
        pytest.skip(f'{package} is not installed')
    root = os.path.dirname(importlib.import_module(package).__file__)
    configs = os.path.join(root, '.mim', 'configs')
    if not os.path.isdir(configs):              # an editable install (mmaction2 here): the repo's own configs/
        configs = os.path.join(os.path.dirname(root), 'configs')
    cfg = Config.fromfile(os.path.join(configs, CASES[case][0]))
    for d in (cfg.model, cfg.model.get('backbone', {})):
        d.pop('init_cfg', None)
        d.pop('pretrained', None)
    torch.manual_seed(0)
    return directory._build_once(copy.deepcopy(cfg), None, cut_point, 'cpu', package).eval()


def _images(n=2):
    return [torch.randint(0, 256, (3, H, W), dtype=torch.uint8, generator=torch.Generator().manual_seed(i))
            for i in range(n)]


@pytest.mark.parametrize('case', list(CASES))
@torch.no_grad()
def test_every_toolbox_runs_on_images_alone(case):
    model = _build(case)
    preds = model.backend(model.feature_frontend(dummy_pipeline(model, _images())), mode='inference')
    assert len(preds) == 2 and all(type(p).__name__ == CASES[case][1] for p in preds)


@torch.no_grad()
def test_it_also_runs_at_cut_point_0():
    model = _build('mmdet', cut_point=0)
    assert len(model.backend(model.feature_frontend(dummy_pipeline(model, _images())), mode='inference')) == 2


def test_the_batch_holds_the_images_unchanged_with_their_sizes():
    model = _build('mmdet')
    images = _images()
    data = dummy_pipeline(model, images)
    assert all(torch.equal(a, b) for a, b in zip(data['inputs'], images))
    meta = data['data_samples'][0].metainfo
    assert meta['img_shape'] == meta['ori_shape'] == (H, W) and meta['scale_factor'] == (1.0, 1.0)


def test_a_path_is_read_with_opencv_and_an_hwc_array_is_accepted(tmp_path):
    import cv2
    model = _build('mmpretrain')
    array = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)
    path = tmp_path / 'image.png'
    cv2.imwrite(str(path), array)
    from_path, from_array = dummy_pipeline(model, [path, array])['inputs']
    expected = torch.from_numpy(array).permute(2, 0, 1)      # BGR, as cv2 reads and writes it
    assert torch.equal(from_path, expected) and torch.equal(from_array, expected)


def test_one_image_alone_is_a_batch_of_one(tmp_path):
    import cv2
    model = _build('mmdet')
    array = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)
    path = tmp_path / 'image.png'
    cv2.imwrite(str(path), array)
    for one in (str(path), path, array, torch.from_numpy(array).permute(2, 0, 1)):
        data = dummy_pipeline(model, one)
        assert len(data['inputs']) == len(data['data_samples']) == 1, type(one)
        assert torch.equal(data['inputs'][0], torch.from_numpy(array).permute(2, 0, 1)), type(one)


def test_video_recognizers_get_a_one_frame_clip():
    image = _images(1)
    assert dummy_pipeline(_build('mmaction-2d'), image)['inputs'][0].shape == (1, 3, H, W)
    assert dummy_pipeline(_build('mmaction-3d'), image)['inputs'][0].shape == (1, 3, 1, H, W)


def test_bad_inputs_are_refused(tmp_path):
    model = _build('mmpretrain')
    with pytest.raises(FileNotFoundError):
        dummy_pipeline(model, [tmp_path / 'missing.png'])
    with pytest.raises(ValueError, match=r'\(C, H, W\)'):
        dummy_pipeline(model, [torch.zeros(1, 3, H, W, dtype=torch.uint8)])
    with pytest.raises(TypeError, match='not a split model'):
        dummy_pipeline(torch.nn.Conv2d(3, 3, 1), _images(1))
