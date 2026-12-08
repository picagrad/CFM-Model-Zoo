"""The generic stage-loop driver and the split_families mixins: frontend + backend equals the class's own forward()
bit for bit, at every cut point, for every case in tests/family_cases.py. CPU, random init, no checkpoints."""
import types

import cfm_model_zoo  # noqa: F401  -- first: the package warns if mmdet/mmseg are imported before it

import pytest
import torch

from cfm_model_zoo import split_backbones as sb
from cfm_model_zoo.split_families import HOOKS, StageLoopSplitMixin, iter_rows
from cfm_model_zoo.split_utils import (SplitBackboneFeatures, SplitStageFeatures, _extract_feat_from_split,
                                       _feature_frontend)

from family_cases import CASES, DEFAULT_HW

_ALLOWED = {'__module__', '__qualname__', '__doc__', '__dict__', '__weakref__', '__firstlineno__',
            '__static_attributes__', 'split_forward', 'num_split_stages', *HOOKS}


def _stub(backbone, cut):
    return types.SimpleNamespace(backbone=backbone, cut_point=cut, with_neck=False)


def _equal(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (type(a) is type(b) and len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b)))
    return a == b


@pytest.mark.parametrize('mixin', sorted({m for _, _, m in iter_rows()} | {StageLoopSplitMixin},
                                         key=lambda m: m.__name__), ids=lambda m: m.__name__)
def test_family_mixins_are_stateless(mixin):
    for klass in mixin.__mro__:
        if klass is object:
            continue
        extra = set(vars(klass)) - _ALLOWED
        assert not extra, f'{klass.__name__} may hold only split_forward, num_split_stages and hooks: {extra}'
        assert '__init__' not in vars(klass) and '__slots__' not in vars(klass)


def _cases_with_cuts():
    for case in CASES:
        if case.in_shape is not None:
            yield pytest.param(case, None, id=f'{case.id}-' + 'x'.join(map(str, case.in_shape)))
            continue
        for hw in case.hw or DEFAULT_HW:
            yield pytest.param(case, hw, id=f'{case.id}-{hw[0]}x{hw[1]}')


def _input(case, hw, n):
    shape = case.in_shape if case.in_shape is not None else (case.channels, *(hw or (case.hw or DEFAULT_HW)[0]))
    return torch.randn(n, *shape)


@pytest.mark.parametrize('case, hw', list(_cases_with_cuts()))
def test_frontend_then_backend_equals_the_unsplit_forward_at_every_cut(case, hw):
    torch.manual_seed(0)
    bb = case.make()
    bb.eval()
    x = _input(case, hw, case.batch)
    with torch.no_grad():
        full = bb(x)
        n = sb.split_backbone_in_place(bb)
        assert isinstance(bb, StageLoopSplitMixin)
        assert _equal(_extract_feat_from_split(_stub(bb, 0), x, use_neck=False), full), 'cut 0 (whole forward)'
        for cut in range(1, n + 1):
            front = _feature_frontend(_stub(bb, cut), x)['inputs']
            if cut == n:    # the last cut hands over the backbone's whole output, exactly as forward() returns it
                assert isinstance(front, SplitBackboneFeatures)
                assert _equal(front.backbone_output(), full), f'cut {n}: the frontend is not the whole forward'
            else:
                assert isinstance(front, SplitStageFeatures)
            outs_before = list(front.outs)
            back = _extract_feat_from_split(_stub(bb, cut), front, use_neck=False)
            assert _equal(back, full), f'cut {cut} of {n}'
            assert len(front.outs) == len(outs_before) and all(a is b for a, b in zip(front.outs, outs_before)), \
                f'cut {cut}: the backend mutated the frontend list'


def _close(a, b) -> bool:
    """For the per-image check only: equal up to 1e-4 of the output's own scale. The unsplit forwards are not
    batch-invariant on CPU (1e-13..4e-3 measured, e.g. mkldnn conv algorithms per batch size; run ledger D15); a
    slicing bug hands back another image's features, far outside this. Bit-exactness is the every-cut test's job."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)) or a.shape != b.shape:
            return False
        scale = max(float(b.abs().max()), 1.0) if b.numel() else 1.0
        return bool((a - b).abs().max() <= 1e-4 * scale) if b.numel() else True
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    return a == b


# Not for the cases whose batch items are not independent samples (case.per_image False): the temporal-shift video
# backbones (TSM, TANet, MobileOne-TSM), whose batch items are the frames of one clip.
@pytest.mark.parametrize('case', [c for c in CASES if c.per_image], ids=lambda c: c.id)
def test_per_image_items_resume_to_the_per_image_forward(case):
    """SplitStageFeatures iterates per image; each item resumes to that image's own forward (within the batch-effect
    tolerance of _close)."""
    torch.manual_seed(0)
    bb = case.make()
    bb.eval()
    x = _input(case, None, 2)
    with torch.no_grad():
        singles = [bb(x[i:i + 1]) for i in range(2)]
        n = sb.split_backbone_in_place(bb)
        cut = max(1, n // 2)
        front = _feature_frontend(_stub(bb, cut), x)['inputs']
        items = list(front)
        assert len(items) == 2
        for item, single in zip(items, singles):
            assert _close(_extract_feat_from_split(_stub(bb, cut), item, use_neck=False), single)


def test_every_installed_row_has_a_case():
    """A ROWS entry needs a case in family_cases.py (being in the bit-exact test IS what verified means)."""
    import importlib.util
    case_classes = set()
    for case in CASES:
        try:
            bb = case.make()
        except pytest.skip.Exception:
            continue
        case_classes.add(f'{type(bb).__module__}.{type(bb).__qualname__}')
    rows = [f'{module}.{name}' for module, name, _ in iter_rows()]   # the same-forward rows: test_split_backbones
    missing = [key for key in rows
               if importlib.util.find_spec(key.split('.')[0]) is not None and key not in case_classes]
    assert not missing, f'rows without a test case: {missing}'


def test_backend_refuses_cut_features_in_another_container():
    """A codec loop that rebuilds an old-style container (or hands a bare tensor) for a driver-split backbone at a cut
    must fail loudly, not run the whole forward on the features."""
    from cfm_model_zoo.split_utils import SplitResNetFeatures
    from mmdet.models.backbones import RegNet
    bb = RegNet(arch='regnetx_400mf')
    sb.split_backbone_in_place(bb)
    with torch.no_grad():
        front = _feature_frontend(_stub(bb, 2), torch.randn(1, 3, 64, 64))['inputs']
        for wrong in (SplitResNetFeatures(outs=list(front.outs), device=front.device), front.outs[-1]):
            with pytest.raises(TypeError, match='SplitStageFeatures'):
                _extract_feat_from_split(_stub(bb, 2), wrong, use_neck=False)
