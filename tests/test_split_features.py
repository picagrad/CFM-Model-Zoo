"""The cut-feature containers share one per-image iteration (SplitFeatures): every container iterates per IMAGE,
slicing every tensor it carries along the batch dim (nested lists / tuples and aux dicts included), and passes
shapes and ints through. CPU, no models."""
import torch

import cfm_model_zoo.directory  # noqa: F401  -- first: the package warns if mmdet/mmseg are imported before it
from cfm_model_zoo.split_utils import (SplitFeatures, SplitNeckFeatures, SplitResNetFeatures, SplitStageFeatures,
                                       SplitSwinFeatures)

CPU = torch.device('cpu')


def test_every_container_is_a_split_features():
    for cls in (SplitNeckFeatures, SplitResNetFeatures, SplitStageFeatures, SplitSwinFeatures):
        assert issubclass(cls, SplitFeatures)


def test_neck_features_with_nested_tuples_iterate_per_image():
    # DistilledVisionTransformer's backbone (and so the neck cut of a DeiT-distilled classifier) returns a tuple of
    # (cls_token, dist_token) tuples, not a tensor per level
    outs = [(torch.randn(3, 384), torch.randn(3, 384))]
    feats = SplitNeckFeatures(outs=outs, device=CPU)
    assert len(feats) == 3
    items = list(feats)
    assert len(items) == 3
    for i, item in enumerate(items):
        assert isinstance(item, SplitNeckFeatures)
        assert isinstance(item.outs[0], tuple)
        assert all(torch.equal(a, o[i:i + 1]) for a, o in zip(item.outs[0], outs[0]))


def test_swin_features_keep_their_hw_shape_and_slice_x():
    outs = [torch.randn(2, 96, 8, 8), torch.randn(2, 64, 96)]
    x = torch.randn(2, 64, 96)
    items = list(SplitSwinFeatures(outs=outs, hw_shape=(8, 8), device=CPU, x=x))
    assert len(items) == 2
    for i, item in enumerate(items):
        assert isinstance(item, SplitSwinFeatures)
        assert item.hw_shape == (8, 8)
        assert torch.equal(item.x, x[i:i + 1])
        assert all(torch.equal(a, o[i:i + 1]) for a, o in zip(item.outs, outs))


def test_resnet_features_iterate_per_image_and_leave_x_none():
    outs = [torch.randn(4, 64, 16, 16), torch.randn(4, 128, 8, 8)]
    items = list(SplitResNetFeatures(outs=outs, device=CPU))
    assert len(items) == 4
    for i, item in enumerate(items):
        assert item.x is None
        assert all(torch.equal(a, o[i:i + 1]) for a, o in zip(item.outs, outs))


def test_stage_features_slice_aux_by_group_and_pass_ints_through():
    group = 3
    outs = [torch.randn(2 * group, 8, 4, 4)]
    aux = {'hw': (4, 4), 'frames': 5, 'tokens': torch.randn(2 * group, 7)}
    items = list(SplitStageFeatures(outs=outs, device=CPU, aux=aux, group=group))
    assert len(items) == 2
    for i, item in enumerate(items):
        rows = slice(i * group, (i + 1) * group)
        assert item.group == group
        assert torch.equal(item.outs[0], outs[0][rows])
        assert item.aux['hw'] == (4, 4) and item.aux['frames'] == 5
        assert torch.equal(item.aux['tokens'], aux['tokens'][rows])


def test_iteration_never_mutates_the_container():
    outs = [torch.randn(2, 8)]
    feats = SplitNeckFeatures(outs=outs, device=CPU)
    list(feats)
    assert feats.outs is outs and len(outs) == 1 and outs[0].shape[0] == 2


def test_an_empty_container_has_no_items():
    assert len(SplitNeckFeatures(outs=[], device=CPU)) == 0
    assert list(SplitStageFeatures(outs=[], device=CPU)) == []
