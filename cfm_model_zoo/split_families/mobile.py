"""Mobile and efficient ConvNets: a stem, then a loop over a list of layers (``self.layers``, or the stages of
MobileOne), the outputs of some of them collected and returned.

The forwards in this group read the same except in the stem, in what the output stages are and in the return
container:

==============================  =============================  ============================  ==================
mixin                           stem                           output stages                 returns
==============================  =============================  ============================  ==================
MobileNetV2SplitMixin           ``conv1``                      ``out_indices``               a tuple
MobileNetV2BareSplitMixin       ``conv1``                      ``out_indices``               a bare tensor if one
MobileNetV3SplitMixin           ``conv1``                      ``out_indices`` or the        a tuple
                                                               same index counted from the end
MobileNetV3SegSplitMixin        none (``layer0`` is a unit)    ``out_indices``               a list
ViPNASMobileNetV3SplitMixin     ``conv1``                      the last unit only            ``(x,)``
MobileOneSplitMixin             ``stage0``                     ``out_indices``               a tuple
MobileOneTSMSplitMixin          ``stage0`` (shift-wrapped)     ``out_indices`` (one only)    the tensor, unwrapped
ShuffleNetSplitMixin            ``conv1``, ``maxpool``         ``out_indices``               a tuple
LayerListSplitMixin             none (layer 0 is a unit)       ``out_indices``               a tuple
==============================  =============================  ============================  ==================

``LayerListSplitMixin`` is EfficientNet (mmdet, mmpretrain) and EfficientNetV2: their first conv is the first entry
of ``self.layers``, so it is unit 0 and cut 1 is after it.

Classes that inherit one of these forwards (mmaction2's ``MobileNetV2TSM``: its temporal shift only wraps blocks
inside the layers) need no row: they are accepted through the forward owner. mmpretrain's ``MobileNetV3`` is already
split by ``CSPLayersSplitMixin`` (``split_backbones``), so it is not here.
"""
from .driver import StageLoopSplitMixin


def _named(self, names):
    return [getattr(self, name) for name in names]


class _NamedLayersSplitMixin(StageLoopSplitMixin):
    """The units are the modules named by ``self.layers`` (a list of attribute names), in order."""

    def _split_units(self):
        return _named(self, self.layers)


class MobileNetV2SplitMixin(_NamedLayersSplitMixin):
    """MobileNetV2 of mmdet, mmpose and mmpretrain (the same forward text): ``conv1``, then the named layers; a
    tuple of the output stages."""

    def _split_stem(self, s):
        s.x = self.conv1(s.x)


class MobileNetV2BareSplitMixin(MobileNetV2SplitMixin):
    """MobileNetV2 of mmseg and mmaction2 (``MobileNetV2TSM`` inherits it): as the tuple version, but the one output
    tensor is returned bare when ``out_indices`` has a single entry."""

    def _split_return(self, outs):
        return outs[0] if len(outs) == 1 else tuple(outs)


class MobileNetV3SplitMixin(MobileNetV2SplitMixin):
    """mmpose ``MobileNetV3``: ``conv1``, then the named layers. An output stage is an index in ``out_indices`` or
    that index counted from the end (``i - len(self.layers)``, so ``-1`` is the last layer)."""

    def _split_is_out(self, i):
        return i in self.out_indices or i - len(self.layers) in self.out_indices


class MobileNetV3SegSplitMixin(_NamedLayersSplitMixin):
    """mmseg ``MobileNetV3``: no separate stem (``layer0``, a conv, is the first named layer and so unit 0); the
    outputs come back in a list."""

    def _split_return(self, outs):
        return outs


class ViPNASMobileNetV3SplitMixin(MobileNetV2SplitMixin):
    """mmpose ``ViPNAS_MobileNetV3``: ``conv1``, then the named layers; it has no ``out_indices`` and returns the
    last layer's tensor as ``(x,)``, so only the last unit is an output stage."""

    def _split_is_out(self, i):
        return i == len(self._split_units()) - 1


class MobileOneSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``MobileOne``: ``stage0``, then the stages named by ``self.stages`` (a plain list of names)."""

    def _split_stem(self, s):
        s.x = self.stage0(s.x)

    def _split_units(self):
        return _named(self, self.stages)


class MobileOneTSMSplitMixin(MobileOneSplitMixin):
    """mmaction2 ``MobileOneTSM``: ``MobileOne``'s forward, unwrapped: it calls ``super().forward``, asserts the
    result is a 1-tuple and returns its element. ``stage0`` and every block are wrapped in temporal shifts, which
    the stem and the units call as they stand."""

    def _split_return(self, outs):
        assert len(outs) == 1
        return outs[0]


class ShuffleNetSplitMixin(StageLoopSplitMixin):
    """ShuffleNetV1 and ShuffleNetV2 of mmpretrain and mmpose (the same forward text): ``conv1``, ``maxpool``, then
    the entries of the ``self.layers`` ModuleList (V2's final 1x1 conv is its last entry)."""

    def _split_stem(self, s):
        s.x = self.maxpool(self.conv1(s.x))

    def _split_units(self):
        return list(self.layers)


class LayerListSplitMixin(StageLoopSplitMixin):
    """EfficientNet (mmdet, mmpretrain) and mmpretrain's EfficientNetV2: every step, the first conv and the last
    conv included, is an entry of the ``self.layers`` ModuleList. mmdet's list is cut short after the last output
    index; the units are whatever the list holds."""

    def _split_units(self):
        return list(self.layers)


ROWS = [
    ('mmdet.models.backbones.mobilenet_v2', 'MobileNetV2', MobileNetV2SplitMixin),
    ('mmpose.models.backbones.mobilenet_v2', 'MobileNetV2', MobileNetV2SplitMixin),
    ('mmpretrain.models.backbones.mobilenet_v2', 'MobileNetV2', MobileNetV2SplitMixin),
    ('mmseg.models.backbones.mobilenet_v2', 'MobileNetV2', MobileNetV2BareSplitMixin),
    ('mmaction.models.backbones.mobilenet_v2', 'MobileNetV2', MobileNetV2BareSplitMixin),
    ('mmseg.models.backbones.mobilenet_v3', 'MobileNetV3', MobileNetV3SegSplitMixin),
    ('mmpose.models.backbones.mobilenet_v3', 'MobileNetV3', MobileNetV3SplitMixin),
    ('mmpose.models.backbones.vipnas_mbv3', 'ViPNAS_MobileNetV3', ViPNASMobileNetV3SplitMixin),
    ('mmpretrain.models.backbones.mobileone', 'MobileOne', MobileOneSplitMixin),
    ('mmaction.models.backbones.mobileone_tsm', 'MobileOneTSM', MobileOneTSMSplitMixin),
    ('mmpretrain.models.backbones.shufflenet_v1', 'ShuffleNetV1', ShuffleNetSplitMixin),
    ('mmpretrain.models.backbones.shufflenet_v2', 'ShuffleNetV2', ShuffleNetSplitMixin),
    ('mmpose.models.backbones.shufflenet_v1', 'ShuffleNetV1', ShuffleNetSplitMixin),
    ('mmpose.models.backbones.shufflenet_v2', 'ShuffleNetV2', ShuffleNetSplitMixin),
    ('mmdet.models.backbones.efficientnet', 'EfficientNet', LayerListSplitMixin),
    ('mmpretrain.models.backbones.efficientnet', 'EfficientNet', LayerListSplitMixin),
    ('mmpretrain.models.backbones.efficientnet_v2', 'EfficientNetV2', LayerListSplitMixin),
]
