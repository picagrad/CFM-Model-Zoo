"""ResNet-pattern stage loops of mmaction2 (2-D per frame and 3-D video) and mmpretrain's ``ResNet_CIFAR``.

Every class here runs a conv stem, then ``self.res_layers`` in order; they differ in the stem, in an op that
runs at a fixed position, in what the output stages are and in the return container:

=====================  ===========================================  ==================  =====================
mixin                  stem / fixed op                              output stages       returns
=====================  ===========================================  ==================  =====================
ResNetActionSplit      conv1, maxpool                               ``out_indices``     a bare tensor if one
ResNet3dSplit          conv1, maxpool if ``with_pool1``;            ``out_indices``     a bare tensor if one
                       ``pool2`` after unit 0 if ``with_pool2``
ResNet2Plus1dSplit     conv1, maxpool                               the last unit       the last tensor
X3DSplit               conv1_s, conv1_t; ``conv5`` = last unit      the last unit       the last tensor
ResNetAudioSplit       conv1                                        the last unit       the last tensor
C2DSplit               2-D ops on N*T frames, 3-D pools by reshape  ``out_indices``     a bare tensor if one
RegNetSplit (reused)   conv1, norm1, relu (``ResNet_CIFAR``)        ``out_indices``     a tuple
=====================  ===========================================  ==================  =====================

Subclasses that inherit one of these forwards (``ResNetTSM``, ``TANet``, ``ResNetTIN``: ResNet's; ``ResNet3dCSN``,
``ResNet3dSlowOnly``: ResNet3d's) need no row: they are accepted through the forward owner.
"""
from .driver import StageLoopSplitMixin
from .resnet_like import RegNetSplitMixin


def _res_layers(self):
    return [getattr(self, name) for name in self.res_layers]


def _one_or_tuple(outs):
    """``if len(outs) == 1: return outs[0]`` / ``return tuple(outs)``, as these forwards do."""
    return outs[0] if len(outs) == 1 else tuple(outs)


class ResNetActionSplitMixin(StageLoopSplitMixin):
    """mmaction2 ``ResNet`` (a 2-D ConvModule ``conv1`` stem + ``maxpool``, then ``res_layers``). Returns the one
    output tensor bare when ``out_indices`` has one entry, else a tuple. ``ResNetTSM`` (``temporal_pool`` makes
    layer2 halve the batch: the batch the cut tensor carries is then not the input's), ``TANet`` and ``ResNetTIN``
    inherit this forward."""

    def _split_stem(self, s):
        s.x = self.maxpool(self.conv1(s.x))

    def _split_units(self):
        return _res_layers(self)

    def _split_return(self, outs):
        return _one_or_tuple(outs)


class ResNet3dSplitMixin(StageLoopSplitMixin):
    """mmaction2 ``ResNet3d`` (also ``ResNet3dSlowOnly`` and ``ResNet3dCSN``, which inherit its forward): ``conv1``,
    ``maxpool`` only if ``with_pool1``, then ``res_layers``. ``pool2`` runs after unit 0 whenever ``with_pool2`` is
    set, whether or not unit 0 is an output stage, so it is part of unit 0's step: the cut tensor after unit 0 is
    the pooled one. Returns the one output tensor bare when ``out_indices`` has one entry, else a tuple."""

    def _split_stem(self, s):
        s.x = self.conv1(s.x)
        if self.with_pool1:
            s.x = self.maxpool(s.x)

    def _split_units(self):
        return _res_layers(self)

    def _split_step(self, i, unit, s):
        s.x = unit(s.x)
        if i == 0 and self.with_pool2:
            s.x = self.pool2(s.x)

    def _split_return(self, outs):
        return _one_or_tuple(outs)


class _LastUnitOutputMixin(StageLoopSplitMixin):
    """For the forwards that ignore ``out_indices`` and return the last unit's tensor: only the last unit is an
    output stage, and the return is that tensor bare."""

    def _split_is_out(self, i):
        return i == len(self._split_units()) - 1

    def _split_return(self, outs):
        return outs[-1]


class ResNet2Plus1dSplitMixin(_LastUnitOutputMixin):
    """mmaction2 ``ResNet2Plus1d``: ``conv1``, ``maxpool``, ``res_layers`` with NO ``pool2`` (its own forward), and
    it returns the last stage's tensor whatever ``out_indices`` says."""

    def _split_stem(self, s):
        s.x = self.maxpool(self.conv1(s.x))

    def _split_units(self):
        return _res_layers(self)


class X3DSplitMixin(_LastUnitOutputMixin):
    """mmaction2 ``X3D``: ``conv1_s``, ``conv1_t``, ``res_layers``, then ``conv5``, and the last tensor is returned.
    ``conv5`` runs after the loop, so it is its own last unit: the units are the res layers plus ``conv5`` (one more
    cut point than the res layers give; a cut before it carries the last res layer's tensor)."""

    def _split_stem(self, s):
        s.x = self.conv1_t(self.conv1_s(s.x))

    def _split_units(self):
        return _res_layers(self) + [self.conv5]


class ResNetAudioSplitMixin(_LastUnitOutputMixin):
    """mmaction2 ``ResNetAudio``: ``conv1`` (a 1-channel spectrogram input), ``res_layers``, the last tensor."""

    def _split_stem(self, s):
        s.x = self.conv1(s.x)

    def _split_units(self):
        return _res_layers(self)


def _to_2d(x):
    """(N, C, T, H, W) -> (N x T, C, H, W), as C2D's own helper."""
    x = x.permute((0, 2, 1, 3, 4))
    return x.reshape(-1, x.shape[2], x.shape[3], x.shape[4])


def _to_3d(x, frames):
    """(N x T, C, H, W) -> (N, C, T, H, W). C2D's helper reshapes to the input's batch size; the batch is
    ``x.shape[0] // frames`` here, which is the same number, so a cut tensor sliced to one sample still resumes."""
    x = x.reshape(x.shape[0] // frames, -1, x.shape[1], x.shape[2], x.shape[3])
    return x.permute((0, 2, 1, 3, 4))


class C2DSplitMixin(StageLoopSplitMixin):
    """mmaction2 ``C2D``: 2-D convs on the N*T frames, with the 3-D max pools applied through a reshape to
    (N, C, T, H, W) and back. Between units the main tensor is kept in its 5-D (N, C, T, H, W) form, so the cut
    tensor's batch dim is the SAMPLE: in the N*T frame form the per-image iteration would slice it per FRAME (found
    by the per-image test, 2026-11-27). Each unit runs on the 2-D view; the permute/reshape between the two forms is
    exact, so the numbers are the forward's. Returns the one output tensor bare when ``out_indices`` has one entry,
    else a tuple.

    The forward rebinds x to 5-D at an output stage, so its next 2-D unit gets a 5-D tensor and fails: the forward
    only runs when the output stage is the last one. Here an earlier output stage would not fail; stock never runs
    that case, so there is nothing to compare."""

    def _split_stem(self, s):
        frames = s.x.shape[2]
        x = self.conv1(_to_2d(s.x))
        s.x = self.maxpool3d_1(_to_3d(x, frames))

    def _split_units(self):
        return _res_layers(self)

    def _split_step(self, i, unit, s):
        frames = s.x.shape[2]
        x = _to_3d(unit(_to_2d(s.x)), frames)
        s.x = self.maxpool3d_2(x) if i == 0 else x

    def _split_post(self, i, s):
        return s.x

    def _split_return(self, outs):
        return _one_or_tuple(outs)


ROWS = [
    ('mmaction.models.backbones.resnet', 'ResNet', ResNetActionSplitMixin),
    ('mmaction.models.backbones.resnet3d', 'ResNet3d', ResNet3dSplitMixin),
    ('mmaction.models.backbones.resnet2plus1d', 'ResNet2Plus1d', ResNet2Plus1dSplitMixin),
    ('mmaction.models.backbones.x3d', 'X3D', X3DSplitMixin),
    ('mmaction.models.backbones.resnet_audio', 'ResNetAudio', ResNetAudioSplitMixin),
    ('mmaction.models.backbones.c2d', 'C2D', C2DSplitMixin),
    # same forward as RegNet's (conv1/norm1/relu stem, no maxpool, a tuple): reuse its mixin
    ('mmpretrain.models.backbones.resnet_cifar', 'ResNet_CIFAR', RegNetSplitMixin),
]
