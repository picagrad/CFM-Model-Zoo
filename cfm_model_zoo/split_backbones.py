"""Split backbones.

A backbone is split by re-classing it IN PLACE onto a generated class ``<Pkg>Split<ExactClass>``
(``MMDetSplitResNet``, ``MMSegSplitSwinTransformer``) whose MRO is ``(<Family>SplitMixin, <ExactClass>)``.
The families: Swin (``SwinSplitMixin``), and the ConvNets under ``SplitConvNetMixin`` -- ResNet
(``ResNetSplitMixin``) and the CSP backbones of YOLOX and RTMDet (``CSPLayersSplitMixin``).
The mixins hold only ``split_forward`` and the ``num_split_stages`` property: no ``__init__`` and no
attributes, so swapping ``__class__`` on an already-built backbone skips nothing. The class is generated
from the EXACT backbone class (never a base class, which would drop a subclass's overrides), cached, and
published as an attribute of this module under its own name so pickling resolves it; ``__getattr__``
regenerates it in a fresh process. The package prefix is needed because mmdet and mmseg both define
``SwinTransformer``, ``ResNet``, ``ResNetV1d`` and ``ResNeXt``, and pickle finds a class by ``module.name``.
The names used before, ``Split<ExactClass>_<pkg>``, still resolve to the same classes (old pickles load).
A checkpoint loads into the generated class as into the stock one: its ``_load_from_state_dict`` runs the stock
class's with ``__class__`` set to the stock class while it runs (``_stock_load_from_state_dict``).

``split_forward`` is OUR re-implementation of a backbone's ``forward()``, cut in two. Only classes it
has been verified against may be split (VERIFIED_BACKBONES; a user's own class through
``register_split_backbone``), plus subclasses that inherit a verified ``forward()`` unchanged; anything else raises ``TypeError`` at construction rather than silently
computing something other than the model's own forward. A subclass of one of the generated Split
classes must override ``split_forward`` or guarantee it stays correct: that is on the subclasser.

Pickling across processes: ``__getattr__`` regenerates ``<Pkg>Split<Name>`` for the packages in
``naming.SPLIT_PACKAGES`` (the class is looked up in that package's MODELS registry). An accepted backbone class from any other
package (e.g. a library user's own ResNet subclass in ``my_models``, named ``MyModelsSplit<Name>``) is
split and pickles within the process that generated it, but a fresh process cannot resolve it by name.
Such classes are not rejected.
"""
import contextlib
import importlib
import re
import sys
from typing import List, Optional, Tuple, Union

import torch

from .naming import PACKAGE_PATTERN, PACKAGE_PREFIX, PREFIX_PATTERN, split_class_name
from .split_families import StageLoopSplitMixin, verified_by_name

try:
    from mmdet.models.backbones import (CSPDarknet as _MMDetCSPDarknet, CSPNeXt as _MMDetCSPNeXt,
                                        ResNet as _MMDetResNet, SwinTransformer as _MMDetSwin)
    MMDET_AVAILABLE = True
except ImportError:
    _MMDetResNet = _MMDetSwin = _MMDetCSPDarknet = _MMDetCSPNeXt = None
    MMDET_AVAILABLE = False

try:
    from mmseg.models.backbones import (ResNet as _MMSegResNet, ResNetV1c as _MMSegResNetV1c,
                                        SwinTransformer as _MMSegSwin)
    MMSEG_AVAILABLE = True
except ImportError:
    _MMSegResNet = _MMSegResNetV1c = _MMSegSwin = None
    MMSEG_AVAILABLE = False


class SwinSplitMixin:
    """``split_forward`` for mmdet's and mmseg's ``SwinTransformer``. Stateless by contract (no
    ``__init__``, no attributes). No ``__slots__``: it would break the in-place ``__class__`` swap."""

    @property
    def num_split_stages(self) -> int:
        """The number of stages a cut can follow (cut_point 1..num_split_stages)."""
        return len(self.stages)

    def split_forward(self,
                      x: torch.Tensor,
                      hw_shape: Tuple = (0, 0),
                      outs: List[torch.Tensor] = [],
                      input_layer: int = 0,
                      output_layer: Optional[int] = None) -> Union[Tuple[Tuple, List[torch.Tensor]], List[torch.Tensor]]:
        if input_layer == 0:
            x, hw_shape = self.patch_embed(x)

            if self.use_abs_pos_embed:
                x = x + self.absolute_pos_embed
            x = self.drop_after_pos(x)

        for i, stage in enumerate(self.stages):
            if i < input_layer - 1:
                continue
            if i == input_layer - 1:
                out = outs[-1]
                outs = outs[:-1]
                out_hw_shape = hw_shape
                if stage.downsample != None:  # noqa: E711 -- kept verbatim from SplitSwinTransformer
                    x, hw_shape = stage.downsample(out, out_hw_shape)
                else:
                    x, hw_shape = out, out_hw_shape
            else:
                x, hw_shape, out, out_hw_shape = stage(x, hw_shape)
            if i == output_layer:
                return out_hw_shape, outs + [out]
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                out = norm_layer(out)
                out = out.view(-1, *out_hw_shape,
                               self.num_features[i]).permute(0, 3, 1,
                                                             2).contiguous()
                outs = outs + [out]
        return outs


class SplitConvNetMixin:
    """Parent of every ConvNet family's split mixin; no members. ``split_utils`` dispatches on it, so a new
    ConvNet family comes in by subclassing it, without touching ``split_utils``. The contract a subclass
    keeps:

    - ``split_forward(x, outs=[], input_layer=0, output_layer=None)``. The frontend calls it with
      ``output_layer=cut_point-1`` and gets ``tuple(outs + [x])``: the ``out_indices`` outputs before the
      cut plus the cut tensor last. The backend calls it with ``x=None, outs=<that list>,
      input_layer=cut_point``: it takes the cut tensor from ``outs[-1]`` (dropping it from ``outs`` unless
      the cut stage is itself an ``out_indices`` stage) and runs the rest, returning ``tuple(outs)`` exactly
      as the class's own ``forward()`` does. Both halves travel in ``SplitResNetFeatures``.
    - ``num_split_stages``: the number of stages a cut can follow (cut_point 1..num_split_stages).
    - Stateless: no ``__init__``, no attributes, no ``__slots__`` (it would break the ``__class__`` swap).
    - Never mutates the caller's ``outs`` (slice, never ``pop``)."""


class ResNetSplitMixin(SplitConvNetMixin):
    """``split_forward`` for mmdet's and mmseg's ``ResNet`` and the subclasses that inherit its
    ``forward()`` (V1c, V1d, ResNeXt).
    Stateless by contract. Uses mmdet's non-mutating slice: mmseg's version did ``outs.pop(-1)``,
    which mutated the caller's ``SplitResNetFeatures.outs`` list."""

    @property
    def num_split_stages(self) -> int:
        """The number of stages a cut can follow (cut_point 1..num_split_stages)."""
        return len(self.res_layers)

    def split_forward(self,
                      x: Optional[torch.Tensor],
                      outs: List[torch.Tensor] = [],
                      input_layer: int = 0,
                      output_layer: Optional[int] = None) -> Union[Tuple[Tuple, List[torch.Tensor]], List[torch.Tensor]]:
        """Forward function."""

        if input_layer == 0:
            if self.deep_stem:
                x = self.stem(x)
            else:
                x = self.conv1(x)
                x = self.norm1(x)
                x = self.relu(x)
            x = self.maxpool(x)

        for i, layer_name in enumerate(self.res_layers):
            if i < input_layer - 1:
                continue
            if i == input_layer - 1 and x is None:
                if i not in self.out_indices:
                    x = outs[-1]
                    outs = outs[:-1]
                else:
                    x = outs[-1]
                continue
            res_layer = getattr(self, layer_name)
            x = res_layer(x)
            if i == output_layer:
                return tuple(outs + [x])

            if i in self.out_indices:
                outs = outs + [x]

        return tuple(outs)


class CSPLayersSplitMixin(SplitConvNetMixin):
    """``split_forward`` for mmdet's ``CSPDarknet`` (YOLOX) and ``CSPNeXt`` (RTMDet): both run
    ``self.layers = ['stem', 'stage1', ...]`` in order and collect ``out_indices``, which count the stem as
    layer 0. So ``cut_point = k`` cuts after ``self.layers[k-1]``: 1 = after the stem (stride 2), 3 = after
    stage2 (stride 8, YOLOX-l37's tensor), up to ``len(self.layers)``. Ported from the dev repo's
    ``CSPLayersSplitMixin`` (itself from the earlier SplitYoloBackbone) with ResNetSplitMixin's non-mutating
    slice."""

    @property
    def num_split_stages(self) -> int:
        """The number of stages a cut can follow (cut_point 1..num_split_stages); the stem counts as one."""
        return len(self.layers)

    def split_forward(self,
                      x: Optional[torch.Tensor],
                      outs: List[torch.Tensor] = [],
                      input_layer: int = 0,
                      output_layer: Optional[int] = None) -> Tuple[torch.Tensor, ...]:
        for i, layer_name in enumerate(self.layers):
            if i < input_layer - 1:
                continue
            if i == input_layer - 1 and x is None:
                x = outs[-1]
                if i not in self.out_indices:
                    outs = outs[:-1]
                continue
            x = getattr(self, layer_name)(x)
            if i == output_layer:
                return tuple(outs + [x])
            if i in self.out_indices:
                outs = outs + [x]
        return tuple(outs)


SPLIT_MIXINS = (SwinSplitMixin, SplitConvNetMixin, StageLoopSplitMixin)


@contextlib.contextmanager
def _as_class(module: torch.nn.Module, cls: type):
    """Run the block with ``module.__class__`` set to ``cls``; the module's own class is restored however the block
    exits. ``cls`` must share the module's layout (a split class and its stock class do: the mixins add no state)."""
    own = module.__class__
    module.__class__ = cls
    try:
        yield module
    finally:
        module.__class__ = own


def _stock_load_from_state_dict(base: type):
    """The generated split class's ``_load_from_state_dict``: the stock class's own, run with ``__class__`` set to the
    stock class while it runs. A stock load hook may test ``self.__class__ is <its class>`` before converting an old
    checkpoint (mmpretrain's SwinTransformer renames ``norm.`` to ``norm3.`` that way), and on the split class that
    test would fail and the checkpoint's tensors would silently not load. For every other class this runs exactly the
    method the split class would inherit (no mixin defines one). Only this module's own tensors load in this call;
    its children load in their own calls, under their own classes."""
    def _load_from_state_dict(self, *args, **kwargs):
        with _as_class(self, base):
            return base._load_from_state_dict(self, *args, **kwargs)
    return _load_from_state_dict

# Verified backbone classes -> the mixin whose split_forward was verified against them. Verified means:
# frontend + backend (split_forward up to the cut, then resumed) is bit-identical to the class's OWN
# forward() at every cut point 0..max and at an odd input size. Add a class only after repeating that
# comparison for it. The mmdet/mmseg classes of the original families are keyed by class here; every
# split_families row is keyed by '<defining module>.<class name>' in VERIFIED_BY_NAME (matched when a backbone
# is split, so importing this module imports no further mm library). verified_backbones() resolves both.
# Classes from the other libraries whose forward() is the SAME CODE as a class verified below (compared on the
# normalised AST, 2026-11-26): the existing mixins split them unchanged. Their subclasses that inherit that
# forward (mmpose ResNetV1d / ResNeXt / ResNeSt / SEResNet / SEResNeXt / SCNet, mmpretrain ResNetV1c / V1d /
# ResNeXt / ResNeSt / Res2Net / SEResNet / SEResNeXt / SparseResNet) are accepted through their forward owner.
_SAME_FORWARD_ROWS = [
    ('mmpose.models.backbones.resnet', 'ResNet', ResNetSplitMixin),
    ('mmpose.models.backbones.vipnas_resnet', 'ViPNAS_ResNet', ResNetSplitMixin),
    ('mmpretrain.models.backbones.resnet', 'ResNet', ResNetSplitMixin),
    ('mmpose.models.backbones.csp_darknet', 'CSPDarknet', CSPLayersSplitMixin),
    ('mmpose.models.backbones.cspnext', 'CSPNeXt', CSPLayersSplitMixin),
    ('mmpretrain.models.backbones.mobilenet_v3', 'MobileNetV3', CSPLayersSplitMixin),   # its forward = CSP's loop
]
VERIFIED_BY_NAME = {**verified_by_name(), **{f'{m}.{n}': mixin for m, n, mixin in _SAME_FORWARD_ROWS}}
VERIFIED_BACKBONES = {cls: mixin for cls, mixin in (
    (_MMDetResNet, ResNetSplitMixin),
    (_MMSegResNet, ResNetSplitMixin),
    (_MMSegResNetV1c, ResNetSplitMixin),
    (_MMDetSwin, SwinSplitMixin),
    (_MMSegSwin, SwinSplitMixin),
    (_MMDetCSPDarknet, CSPLayersSplitMixin),
    (_MMDetCSPNeXt, CSPLayersSplitMixin),
) if cls is not None}
_SPLIT_BACKBONE_CLASSES = {}   # exact backbone class -> generated split class


def _qualname(cls: type) -> str:
    return f'{cls.__module__}.{cls.__qualname__}'


def _forward_owner(cls: type) -> type:
    """The nearest class in ``cls``'s MRO that defines ``forward``: the forward() ``cls`` actually runs."""
    return next(c for c in cls.__mro__ if 'forward' in vars(c))


def _verified_mixin(cls: type):
    """The mixin verified for exactly ``cls`` (by class, or by its defining module and name), or None."""
    return VERIFIED_BACKBONES.get(cls) or VERIFIED_BY_NAME.get(_qualname(cls))


def verified_backbones() -> dict:
    """Every verified backbone class of the INSTALLED libraries -> its mixin (imports each row's module; a row
    whose library is not installed is left out)."""
    table = dict(VERIFIED_BACKBONES)
    for key, mixin in VERIFIED_BY_NAME.items():
        module, _, name = key.rpartition('.')
        try:
            cls = getattr(importlib.import_module(module), name)
        except ImportError:
            continue
        table[cls] = mixin
    return table


def split_backbone_class_name(base: type) -> str:
    """``<Pkg>Split<Class>``: ``MMDetSplitResNet`` for mmdet's ResNet."""
    return split_class_name(base.__name__, base.__module__.split('.')[0])


def _old_split_backbone_class_name(base: type) -> str:
    """The name used before ``<Pkg>Split<Class>``, kept as an alias: ``SplitResNet_mmdet``."""
    return f'Split{base.__name__}_{base.__module__.split(".")[0]}'


def get_split_backbone_class(base: type) -> type:
    """The generated split class for the EXACT backbone class ``base`` (cached).

    Accepted iff ``base`` itself is in VERIFIED_BACKBONES, or the nearest class in its MRO that
    defines forward() is (a verified ancestor whose forward() ``base`` inherits unchanged: ResNeXt,
    ResNetV1d). The exact class's own entry wins when both are verified. A class
    that overrides forward() (RegNet, DetectoRS_ResNet) or belongs to no verified family (MobileNetV2)
    raises TypeError: split_forward follows the verified class's forward and could silently differ.
    """
    if issubclass(base, SPLIT_MIXINS):
        return base   # already split (a subclass of a Split class keeps split_forward correct itself)
    if base in _SPLIT_BACKBONE_CLASSES:
        return _SPLIT_BACKBONE_CLASSES[base]
    owner = _forward_owner(base)
    mixin = _verified_mixin(base) or _verified_mixin(owner)
    if mixin is None:
        via = '' if owner is base else f' (it runs the forward() of {_qualname(owner)})'
        raise TypeError(
            f'Backbone {_qualname(base)} cannot be split: split_forward has not been verified against its '
            f'forward(){via}. Verify that the split composition is bit-identical to forward() at every cut '
            f'point, then register it: register_split_backbone({base.__name__}, <its split mixin>) (or, in this '
            f'library, a VERIFIED_BACKBONES or split_families ROWS entry). '
            f'Verified: {", ".join(sorted([_qualname(c) for c in VERIFIED_BACKBONES] + list(VERIFIED_BY_NAME)))}.')
    name = split_backbone_class_name(base)
    cls = type(name, (mixin, base), {'__module__': __name__, '__qualname__': name,
                                     '_load_from_state_dict': _stock_load_from_state_dict(base)})
    setattr(sys.modules[__name__], name, cls)
    setattr(sys.modules[__name__], _old_split_backbone_class_name(base), cls)   # the legacy name, same class
    _SPLIT_BACKBONE_CLASSES[base] = cls
    return cls


def split_backbone_in_place(backbone: torch.nn.Module) -> int:
    """Re-class an already-built backbone onto its split class (nothing is rebuilt or copied) and return
    its number of stages, ``num_split_stages``: the valid cut points are 0..that number."""
    backbone.__class__ = get_split_backbone_class(type(backbone))
    return backbone.num_split_stages


def register_split_backbone(backbone_cls: type, mixin: type) -> type:
    """Make ``backbone_cls`` splittable with ``mixin``, and return its split class.

    ``mixin`` is the split implementation of ``backbone_cls.forward()``: usually a subclass of
    ``StageLoopSplitMixin`` that gives the driver's hooks (``_split_units``, and ``_split_stem``, ``_split_step``,
    ``_split_post``, ``_split_is_out`` or ``_split_return`` where its forward differs from the defaults), or one of
    the library's own mixins when ``backbone_cls`` runs the same forward as a backbone it already splits. Registering
    is the caller's statement that the split is exact: frontend then backend equal to ``backbone_cls.forward()`` at
    every cut point. The library does not check it.

    Registering a class again with the same mixin returns the same split class; with a different mixin, or for a
    class the library already splits with another mixin (also through a parent whose ``forward()`` it inherits, as
    ResNeXt runs ResNet's), it raises ValueError. Subclasses of ``backbone_cls`` that
    inherit its ``forward()`` unchanged are accepted too, as for the library's own backbones.
    """
    if not (isinstance(mixin, type) and issubclass(mixin, SPLIT_MIXINS)):
        raise TypeError(f'register_split_backbone: mixin must be a subclass of one of '
                        f'{", ".join(m.__name__ for m in SPLIT_MIXINS)} (usually StageLoopSplitMixin), got {mixin!r}')
    if not (isinstance(backbone_cls, type) and issubclass(backbone_cls, torch.nn.Module)):
        raise TypeError(f'register_split_backbone: backbone_cls must be an nn.Module class, got {backbone_cls!r}')
    if issubclass(backbone_cls, SPLIT_MIXINS):
        raise TypeError(f'register_split_backbone: {backbone_cls.__name__} is already a split class')
    owner = _forward_owner(backbone_cls)
    existing = _verified_mixin(backbone_cls) or _verified_mixin(owner)   # as get_split_backbone_class resolves it
    if existing is not None and existing is not mixin:
        via = '' if _verified_mixin(backbone_cls) else f' (through the forward() of {_qualname(owner)})'
        raise ValueError(f'register_split_backbone: {_qualname(backbone_cls)} is already split with '
                         f'{existing.__name__}{via}, not {mixin.__name__}')
    VERIFIED_BACKBONES[backbone_cls] = mixin
    return get_split_backbone_class(backbone_cls)


_GENERATED_NAME = re.compile(rf'^(?P<prefix>{PREFIX_PATTERN})Split(?P<base>\w+)$')
_OLD_GENERATED_NAME = re.compile(rf'^Split(?P<base>\w+)_(?P<pkg>{PACKAGE_PATTERN})$')
_PREFIX_PACKAGE = {prefix: package for package, prefix in PACKAGE_PREFIX.items()}


def __getattr__(name):
    """Regenerate ``<Pkg>Split<Name>`` (or its legacy name ``Split<Name>_<pkg>``) on first access in a fresh
    process (unpickling), for every package in ``naming.SPLIT_PACKAGES``."""
    m = _GENERATED_NAME.match(name)
    pkg = _PREFIX_PACKAGE[m['prefix']] if m is not None else None
    if m is None:
        m = _OLD_GENERATED_NAME.match(name)
        pkg = m['pkg'] if m is not None else None
    if m is not None:
        try:
            registry = importlib.import_module(f'{pkg}.registry').MODELS
        except ImportError:     # that library is not installed: no such class, and hasattr() must stay False
            raise AttributeError(f'module {__name__!r} has no attribute {name!r}') from None
        base = registry.get(m['base'])
        if isinstance(base, type) and base.__module__.split('.')[0] == pkg:
            try:
                return get_split_backbone_class(base)
            except TypeError:   # not splittable: no such class, and hasattr() must stay False
                pass
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

