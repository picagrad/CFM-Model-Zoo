"""Backbone mixins: the split composition (frontend then backend) equals each verified class's own forward().
CPU only, random-init backbones, no checkpoints. Ported from the dev repo's tests/test_split_backbones.py
(names follow the library's ``<Pkg>Split<Class>`` scheme; ``split_backbone_in_place`` returns the stage count)."""
import os
import pickle
import subprocess
import sys
import types

import cfm_model_zoo  # noqa: F401  -- first: the package warns if mmdet/mmseg are imported before it

import pytest
import torch

from cfm_model_zoo import split_backbones as sb
from cfm_model_zoo.split_utils import _extract_feat_from_split, _feature_frontend

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# __dict__/__weakref__ are the descriptors Python adds to any slot-less class (not state). The mixins
# must NOT declare __slots__ = (): `backbone.__class__ = ...` then fails with "object layout differs".
_ALLOWED_MIXIN_MEMBERS = {'__module__', '__qualname__', '__doc__', '__dict__', '__weakref__', 'split_forward',
                          'num_split_stages', '__firstlineno__', '__static_attributes__'}
_SWIN_KW = dict(embed_dims=32, depths=(1, 1, 1, 1), num_heads=(1, 2, 4, 8), window_size=7)


def _mmdet_resnet():
    from mmdet.models.backbones import ResNet
    return ResNet(depth=18)


def _mmseg_resnet():
    from mmseg.models.backbones import ResNet
    return ResNet(depth=18)


def _mmseg_resnet_v1c(out_indices=(0, 1, 2, 3)):
    from mmseg.models.backbones import ResNetV1c
    return ResNetV1c(depth=18, out_indices=out_indices)


def _mmdet_resnext():
    from mmdet.models.backbones import ResNeXt
    return ResNeXt(depth=50, groups=32, base_width=4)


def _mmdet_swin():
    from mmdet.models.backbones import SwinTransformer
    return SwinTransformer(**_SWIN_KW)


def _mmseg_swin():
    from mmseg.models.backbones import SwinTransformer
    return SwinTransformer(**_SWIN_KW)


def _mmdet_csp_darknet(out_indices=(2, 3, 4)):
    from mmdet.models.backbones import CSPDarknet      # YOLOX's backbone (its out_indices), small widths
    return CSPDarknet(deepen_factor=0.33, widen_factor=0.25, out_indices=out_indices)


def _mmdet_cspnext(out_indices=(2, 3, 4)):
    from mmdet.models.backbones import CSPNeXt         # RTMDet's backbone, small widths
    return CSPNeXt(deepen_factor=0.167, widen_factor=0.25, out_indices=out_indices)


# One constructor per VERIFIED_BACKBONES entry: being in the bit-exact test below IS what "verified" means.
_VERIFIED_CASES = [_mmdet_resnet, _mmseg_resnet, _mmseg_resnet_v1c, _mmdet_swin, _mmseg_swin,
                   _mmdet_csp_darknet, _mmdet_cspnext]


def _lib(package, name, **kw):
    """A backbone class from another library (skipped when that library is not installed)."""
    def make():
        mod = pytest.importorskip(f'{package}.models.backbones')
        return getattr(mod, name)(**kw)
    make.__name__ = f'{package}.{name}'
    return make


_CSP_SMALL = dict(deepen_factor=0.167, widen_factor=0.25)
# One case per sb._SAME_FORWARD_ROWS entry (test_every_same_forward_row_has_a_case), plus a few subclasses that are
# accepted through those forward owners.
_SAME_FORWARD_CASES = [
    _lib('mmpose', 'ResNet', depth=18, out_indices=(0, 1, 2, 3)),
    _lib('mmpose', 'ViPNAS_ResNet', depth=50, out_indices=(1, 3)),
    _lib('mmpretrain', 'ResNet', depth=18, out_indices=(0, 1, 2, 3)),
    _lib('mmpose', 'CSPDarknet', deepen_factor=0.33, widen_factor=0.25, out_indices=(2, 3, 4)),
    _lib('mmpose', 'CSPNeXt', out_indices=(3, 4), **_CSP_SMALL),
    _lib('mmpretrain', 'MobileNetV3', arch='small', out_indices=(1, 4, 12)),
    _lib('mmpose', 'SCNet', depth=50, out_indices=(0, 1, 2, 3)),
    _lib('mmpretrain', 'Res2Net', depth=50, out_indices=(2, 3)),
    _lib('mmpretrain', 'SEResNet', depth=50, out_indices=(0, 1, 2, 3)),
]


def test_every_same_forward_row_has_a_case():
    import importlib.util
    covered = set()
    for make in _SAME_FORWARD_CASES:
        try:
            cls = type(make())
        except pytest.skip.Exception:
            continue
        covered.add(f'{cls.__module__}.{cls.__qualname__}')
    missing = [f'{m}.{n}' for m, n, _ in sb._SAME_FORWARD_ROWS
               if importlib.util.find_spec(m.split('.')[0]) is not None and f'{m}.{n}' not in covered]
    assert not missing, missing


def _num_cuts(bb):
    """The largest cut_point: one per stage (ResNet's res_layers, Swin's stages; CSP's layers count the stem)."""
    for name in ('res_layers', 'stages', 'layers'):
        if hasattr(bb, name):
            return len(getattr(bb, name))
    raise AttributeError(f'{type(bb).__name__}: no stage list')


def _stub(backbone, cut):
    return types.SimpleNamespace(backbone=backbone, cut_point=cut, with_neck=False)


@pytest.mark.parametrize('mixin', [sb.SwinSplitMixin, sb.SplitConvNetMixin, sb.ResNetSplitMixin,
                                   sb.CSPLayersSplitMixin])  # the split_families mixins: test_split_families.py
def test_mixins_are_stateless(mixin):
    extra = set(vars(mixin)) - _ALLOWED_MIXIN_MEMBERS
    assert not extra, f'a mixin may hold only split_forward and num_split_stages, found {extra}'
    assert '__init__' not in vars(mixin) and '__slots__' not in vars(mixin)


@pytest.mark.parametrize('make, expected, legacy', [
    (_mmdet_resnet, 'MMDetSplitResNet', 'SplitResNet_mmdet'),
    (_mmseg_resnet_v1c, 'MMSegSplitResNetV1c', 'SplitResNetV1c_mmseg'),
    (_mmdet_resnext, 'MMDetSplitResNeXt', 'SplitResNeXt_mmdet'),
    (_mmdet_swin, 'MMDetSplitSwinTransformer', 'SplitSwinTransformer_mmdet'),
    (_mmseg_swin, 'MMSegSplitSwinTransformer', 'SplitSwinTransformer_mmseg'),
    (_mmdet_csp_darknet, 'MMDetSplitCSPDarknet', 'SplitCSPDarknet_mmdet'),
    (_mmdet_cspnext, 'MMDetSplitCSPNeXt', 'SplitCSPNeXt_mmdet'),
])
def test_generated_class_is_the_exact_class_plus_mixin_at_module_level(make, expected, legacy):
    bb = make()
    base = type(bb)
    assert sb.split_backbone_in_place(bb) == _num_cuts(bb)
    cls = type(bb)
    assert cls.__name__ == cls.__qualname__ == expected
    assert cls.__bases__[1] is base, 'must be generated from the EXACT class, never a base class'
    assert cls.__module__ == 'cfm_model_zoo.split_backbones' and getattr(sb, expected) is cls
    assert getattr(sb, legacy) is cls                    # the legacy name resolves to the same class
    assert sb.get_split_backbone_class(base) is cls      # cached
    assert sb.get_split_backbone_class(cls) is cls       # already split -> unchanged


def test_every_verified_backbone_has_an_equivalence_case():
    """Adding a class to VERIFIED_BACKBONES requires adding its constructor to _VERIFIED_CASES."""
    assert {type(make()) for make in _VERIFIED_CASES} == set(sb.VERIFIED_BACKBONES)   # the class-keyed rows


def _cuts_per_case():
    """(make, cut) for every cut point each class has, so no case is generated past a class's last cut.
    + ResNeXt: not verified itself, accepted because it inherits mmdet ResNet.forward; checked here too.
    + the same-forward classes of the other libraries."""
    for make in _VERIFIED_CASES + [_mmdet_resnext] + _SAME_FORWARD_CASES:
        try:
            n = _num_cuts(make())
        except pytest.skip.Exception:
            n = 0                   # its toolbox is not installed: one case, which skips saying so
        for cut in range(n + 1):
            yield pytest.param(make, cut, id=f'{make.__name__}-{cut}')


@pytest.mark.parametrize('make, cut', list(_cuts_per_case()))
@pytest.mark.parametrize('hw', [(224, 224), (231, 301)])
def test_frontend_then_backend_equals_the_unsplit_forward(make, hw, cut):
    torch.manual_seed(0)
    bb = make()
    if type(bb).__name__ == 'CSPDarknet':   # its Focus stem needs even sides (odd ones fail in its own forward)
        hw = tuple(n + n % 2 for n in hw)    # (231, 301) -> (232, 302): still not a multiple of 32
    bb.eval()       # mmdet/mmseg backbone train() returns None, so .eval() cannot be chained
    x = torch.randn(1, 3, *hw)
    with torch.no_grad():
        full = bb(x)
        sb.split_backbone_in_place(bb)
        front = _feature_frontend(_stub(bb, cut), x)
        back = _extract_feat_from_split(_stub(bb, cut), front['inputs'], use_neck=False)
    assert len(back) == len(full)
    assert all(torch.equal(a, b) for a, b in zip(back, full))


# Cut at a stage NOT in out_indices (here also before the first out index): the backend must drop the cut
# tensor from a copy, not the caller's list.
@pytest.mark.parametrize('make, cut', [(lambda: _mmseg_resnet_v1c(out_indices=(1, 2, 3)), 1),
                                       (lambda: _mmdet_csp_darknet(out_indices=(3, 4)), 3),
                                       (lambda: _mmdet_cspnext(out_indices=(3, 4)), 3)])
def test_backend_does_not_mutate_the_frontend_feature_list(make, cut):
    bb = make()
    bb.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        full = bb(x)
        sb.split_backbone_in_place(bb)
        front = _feature_frontend(_stub(bb, cut), x)
        n_before = len(front['inputs'].outs)
        back = _extract_feat_from_split(_stub(bb, cut), front['inputs'], use_neck=False)
    assert len(front['inputs'].outs) == n_before
    assert len(back) == len(full) and all(torch.equal(a, b) for a, b in zip(back, full))


_NOT_VERIFIED = r'cannot be split: split_forward has not been verified against its forward\(\)'


def test_subclass_that_inherits_a_verified_forward_is_accepted():
    from mmdet.models.backbones import ResNet, ResNeXt
    assert ResNeXt.forward is ResNet.forward and ResNeXt not in sb.VERIFIED_BACKBONES
    assert sb.get_split_backbone_class(ResNeXt).__name__ == 'MMDetSplitResNeXt'


def test_subclass_that_overrides_forward_raises():
    # DetectoRS_ResNet: never split (its RFP configs need the input image at the backend; user, 2026-11-26)
    from mmdet.models.backbones import DetectoRS_ResNet, ResNet
    assert issubclass(DetectoRS_ResNet, ResNet) and DetectoRS_ResNet.forward is not ResNet.forward
    with pytest.raises(TypeError, match=r'mmdet\.models\.backbones\.detectors_resnet\.DetectoRS_ResNet '
                                        + _NOT_VERIFIED):
        sb.get_split_backbone_class(DetectoRS_ResNet)


def test_synthetic_subclass_that_overrides_forward_raises_at_split_time():
    from mmdet.models.backbones import ResNet

    class _CustomForwardResNet(ResNet):
        def forward(self, x):
            return super().forward(x)

    bb = _CustomForwardResNet(depth=18)
    with pytest.raises(TypeError, match=r'_CustomForwardResNet ' + _NOT_VERIFIED):
        sb.split_backbone_in_place(bb)
    assert type(bb) is _CustomForwardResNet, 'a refused backbone is left untouched'


def test_backbone_outside_the_verified_families_raises_typeerror_naming_the_class():
    from mmseg.models.backbones import BiSeNetV2      # a two-path network: not a stage loop, not split
    with pytest.raises(TypeError, match=r'BiSeNetV2 ' + _NOT_VERIFIED):
        sb.split_backbone_in_place(BiSeNetV2())


def test_module_getattr_does_not_generate_an_unverified_class():
    assert not hasattr(sb, 'MMDetSplitDetectoRS_ResNet') and not hasattr(sb, 'SplitDetectoRS_ResNet_mmdet')


@pytest.mark.parametrize('make, name', [(_mmdet_resnet, 'MMDetSplitResNet'),
                                        (_mmdet_cspnext, 'MMDetSplitCSPNeXt')])
def test_split_backbone_unpickles_in_a_fresh_process(tmp_path, make, name):
    bb = make()
    sb.split_backbone_in_place(bb)
    path = tmp_path / 'bb.pkl'
    path.write_bytes(pickle.dumps(bb))
    code = ('import cfm_model_zoo, pickle; '
            f'bb = pickle.loads(open({str(path)!r}, "rb").read()); '
            'print(type(bb).__module__, type(bb).__name__, hasattr(bb, "split_forward"))')
    r = subprocess.run([sys.executable, '-c', code], cwd=REPO_ROOT, capture_output=True, text=True,
                       env={**os.environ, 'PYTHONPATH': REPO_ROOT, 'CUDA_VISIBLE_DEVICES': ''}, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout.split()[-3:] == ['cfm_model_zoo.split_backbones', name, 'True']


def test_verified_exact_class_is_accepted_when_its_forward_owner_is_also_verified():
    # mmseg ResNetV1c is verified itself AND runs the forward() of mmseg ResNet (also verified).
    from mmseg.models.backbones import ResNet, ResNetV1c
    assert sb._forward_owner(ResNetV1c) is ResNet
    assert ResNetV1c in sb.VERIFIED_BACKBONES and ResNet in sb.VERIFIED_BACKBONES
    assert sb.get_split_backbone_class(ResNetV1c).__bases__ == (sb.ResNetSplitMixin, ResNetV1c)


def test_verified_exact_class_is_accepted_even_if_its_forward_owner_is_not(monkeypatch):
    # Accepted if the EXACT class is verified OR its forward owner is. Remove the owner (mmseg ResNet) from
    # the verified set: ResNetV1c, verified itself, must still be accepted.
    from mmseg.models.backbones import ResNet, ResNetV1c
    name = sb.split_backbone_class_name(ResNetV1c)
    monkeypatch.setattr(sb, name, getattr(sb, name))           # restored on teardown
    monkeypatch.setattr(sb, '_SPLIT_BACKBONE_CLASSES', {})      # force a fresh acceptance decision
    monkeypatch.delitem(sb.VERIFIED_BACKBONES, ResNet)
    assert sb.get_split_backbone_class(ResNetV1c).__bases__ == (sb.ResNetSplitMixin, ResNetV1c)


def test_hypothetical_verified_class_whose_forward_owner_is_unverified_is_accepted(monkeypatch):
    from mmdet.models.backbones import DetectoRS_ResNet as RegNet   # any unverified forward owner will do

    class _VerifiedRegNet(RegNet):     # inherits the owner's forward; the owner itself is NOT verified
        pass

    assert sb._forward_owner(_VerifiedRegNet) is RegNet and sb._verified_mixin(RegNet) is None
    with pytest.raises(TypeError, match=_NOT_VERIFIED):
        sb.get_split_backbone_class(_VerifiedRegNet)
    monkeypatch.setitem(sb.VERIFIED_BACKBONES, _VerifiedRegNet, sb.ResNetSplitMixin)
    name = sb.split_backbone_class_name(_VerifiedRegNet)
    try:
        cls = sb.get_split_backbone_class(_VerifiedRegNet)
        assert cls.__bases__ == (sb.ResNetSplitMixin, _VerifiedRegNet)
    finally:
        sb._SPLIT_BACKBONE_CLASSES.pop(_VerifiedRegNet, None)
        vars(sb).pop(name, None)
        vars(sb).pop(sb._old_split_backbone_class_name(_VerifiedRegNet), None)
