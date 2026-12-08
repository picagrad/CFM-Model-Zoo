"""register_split_backbone: a user's own backbone, split through the driver, then accepted like the library's own.
CPU, random init, no toolbox needed."""
import types

import pytest
import torch
from torch import nn

from cfm_model_zoo import split_backbones as sb
from cfm_model_zoo.split_families import StageLoopSplitMixin
from cfm_model_zoo.split_utils import _extract_feat_from_split, _feature_frontend


class ToyBackbone(nn.Module):
    """A stem and a loop over stages, returning the stages in out_indices: the pattern most backbones follow."""

    def __init__(self, out_indices=(0, 1, 2)):
        super().__init__()
        self.out_indices = out_indices
        self.stem = nn.Conv2d(3, 8, 3, 2, 1)
        self.stages = nn.ModuleList(nn.Sequential(nn.Conv2d(8, 8, 3, 2, 1), nn.ReLU()) for _ in range(3))

    def forward(self, x):
        x = self.stem(x)
        outs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)


class ToyBackboneSplitMixin(StageLoopSplitMixin):
    def _split_stem(self, s):
        s.x = self.stem(s.x)

    def _split_units(self):
        return list(self.stages)


class ToySubclass(ToyBackbone):     # inherits forward() unchanged
    pass


class OtherMixin(StageLoopSplitMixin):
    def _split_units(self):
        return []


@pytest.fixture(autouse=True)
def _restore_tables():
    """Registration edits module-level tables; put them back so other tests see the library's own."""
    verified, generated = dict(sb.VERIFIED_BACKBONES), dict(sb._SPLIT_BACKBONE_CLASSES)
    yield
    sb.VERIFIED_BACKBONES.clear()
    sb.VERIFIED_BACKBONES.update(verified)
    sb._SPLIT_BACKBONE_CLASSES.clear()
    sb._SPLIT_BACKBONE_CLASSES.update(generated)


@pytest.mark.parametrize('out_indices', [(0, 1, 2), (1, 2)])
def test_a_registered_backbone_splits_bit_exact_at_every_cut(out_indices):
    torch.manual_seed(0)
    bb = ToyBackbone(out_indices).eval()
    x = torch.randn(2, 3, 64, 80)
    full = bb(x)
    with pytest.raises(TypeError, match='register_split_backbone'):
        sb.split_backbone_in_place(bb)
    split_cls = sb.register_split_backbone(ToyBackbone, ToyBackboneSplitMixin)
    assert sb.split_backbone_in_place(bb) == 3 and type(bb) is split_cls
    assert all(torch.equal(a, b) for a, b in zip(bb(x), full))      # its own forward is untouched
    for cut in range(1, 3):
        outs, aux = bb.split_forward(x, output_layer=cut - 1)
        back = bb.split_forward(None, outs=outs, aux=aux, input_layer=cut)
        assert len(back) == len(full) and all(torch.equal(a, b) for a, b in zip(back, full)), cut


@pytest.mark.parametrize('out_indices', [(0, 1, 2), (1, 2)])
def test_a_registered_backbone_goes_through_the_models_frontend_and_backend(out_indices):
    """What a split model calls: the frontend and the backend dispatch on the mixin, so a registered backbone
    needs nothing more than its StageLoopSplitMixin subclass to be cut and resumed through the library's API."""
    torch.manual_seed(0)
    bb = ToyBackbone(out_indices).eval()
    x = torch.randn(2, 3, 64, 80)
    full = bb(x)
    sb.register_split_backbone(ToyBackbone, ToyBackboneSplitMixin)
    n = sb.split_backbone_in_place(bb)
    with torch.no_grad():
        for cut in range(0, n + 1):
            model = types.SimpleNamespace(backbone=bb, cut_point=cut, with_neck=False)
            front = _feature_frontend(model, x)['inputs']
            back = _extract_feat_from_split(model, front, use_neck=False)
            assert len(back) == len(full) and all(torch.equal(a, b) for a, b in zip(back, full)), cut


def test_a_subclass_that_inherits_forward_is_accepted_too():
    sb.register_split_backbone(ToyBackbone, ToyBackboneSplitMixin)
    bb = ToySubclass().eval()
    assert sb.split_backbone_in_place(bb) == 3 and isinstance(bb, ToyBackboneSplitMixin)


def test_registering_again_is_idempotent_and_a_different_mixin_is_refused():
    first = sb.register_split_backbone(ToyBackbone, ToyBackboneSplitMixin)
    assert sb.register_split_backbone(ToyBackbone, ToyBackboneSplitMixin) is first
    with pytest.raises(ValueError, match='already split with ToyBackboneSplitMixin'):
        sb.register_split_backbone(ToyBackbone, OtherMixin)


def test_arguments_are_checked():
    with pytest.raises(TypeError, match='mixin must be a subclass'):
        sb.register_split_backbone(ToyBackbone, object)
    with pytest.raises(TypeError, match='nn.Module class'):
        sb.register_split_backbone(object, ToyBackboneSplitMixin)
    split_cls = sb.register_split_backbone(ToyBackbone, ToyBackboneSplitMixin)
    with pytest.raises(TypeError, match='already a split class'):
        sb.register_split_backbone(split_cls, ToyBackboneSplitMixin)


def test_a_subclass_split_through_its_parent_refuses_another_mixin_before_and_after_a_build():
    """ToySubclass runs ToyBackbone's forward, so registering ToyBackbone splits it too: registering the subclass
    with another mixin is refused whether or not its split class was already generated (no import-order effect)."""
    sb.register_split_backbone(ToyBackbone, ToyBackboneSplitMixin)
    with pytest.raises(ValueError, match='through the forward'):
        sb.register_split_backbone(ToySubclass, OtherMixin)
    sb.get_split_backbone_class(ToySubclass)
    with pytest.raises(ValueError, match='through the forward'):
        sb.register_split_backbone(ToySubclass, OtherMixin)
    assert sb.register_split_backbone(ToySubclass, ToyBackboneSplitMixin) is sb.get_split_backbone_class(ToySubclass)


def test_a_library_backbones_subclass_refuses_another_mixin():
    """mmdet's ResNeXt runs ResNet's forward, which the library splits with ResNetSplitMixin."""
    mmdet_backbones = pytest.importorskip('mmdet.models.backbones')
    with pytest.raises(ValueError, match='ResNetSplitMixin'):
        sb.register_split_backbone(mmdet_backbones.ResNeXt, ToyBackboneSplitMixin)
