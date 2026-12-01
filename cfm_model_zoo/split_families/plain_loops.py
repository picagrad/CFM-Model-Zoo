"""The remaining plain stage loops: a stem (or none), then one loop over a list of units, the outputs of some of them
collected and returned.

Most forwards here read the same except in what the units are, in a fixed op that runs at one position and in the
return. Table of the mixins:

==============================  ==========================================  ===============================  ==========
mixin                           units                                       fixed op                         returns
==============================  ==========================================  ===============================  ==========
NamedBlocksSplitMixin           ``self.cr_blocks`` names (Darknet: conv1     none                             a tuple
                                is entry 0)
FeatureOpsSplitMixin            the single ops of ``self.features`` (SSD     none                             a bare
                                VGG)                                                                          tensor if
                                                                                                              one
VGGSplitMixin                   one unit per stage (its slice of             ``classifier`` is one more       a tuple
                                ``features``), plus a classifier unit        unit when ``num_classes > 0``
                                when ``num_classes > 0``
AlexNetSplitMixin               the ops of ``self.features``, plus the       none                             ``(x,)``
                                classifier unit when ``num_classes > 0``
StemStagesSplitMixin            ``self.stages`` (``self.stem`` first)        none                             a tuple
DenseNetSplitMixin              a dense stage and its transition             none                             a tuple
MobileViTSplitMixin             ``self.layers``                              ``conv_1x1_exp`` after the       a tuple
                                                                             last layer
RepVGGSplitMixin                the stages named by ``self.stages``          ``ppf`` after the last stage     a tuple
RepLKNetSplitMixin              a stage (after the previous stage's          ``norm`` on an output stage      a tuple
                                transition)
DLANetSplitMixin                ``level0..level{n-1}``                       none                             a tuple
SECONDSplitMixin                ``self.blocks`` (every block is an output)   none                             a tuple
ResLayersSplitMixin             ``self.res_layers`` (NoStemRegNet)           none                             a tuple
HourglassSplitMixin             one unit per stack                           every stack's ``out_feat``       a list
HourglassAESplitMixin           one unit per stack (the AE update rule)      every stack's ``out_feat``       a list
==============================  ==========================================  ===============================  ==========

Classes that inherit one of these forwards need no row: mmpretrain's ``CSPDarkNet`` / ``CSPResNet`` /
``CSPResNeXt`` run ``CSPNet.forward``, so the one ``CSPNet`` row accepts all three.

Not split here: mmdet3d's ``MinkResNet`` (needs MinkowskiEngine, which this environment does not have).
"""
from .driver import StageLoopSplitMixin


def _named(self, names):
    return [getattr(self, name) for name in names]


def _hourglass_update(self, ind, inter_feat, out_feat, hourglass_feat):
    """The forward's rebuild of ``inter_feat`` between two stacks (mmdet / mmpose ``HourglassNet``)."""
    inter_feat = self.conv1x1s[ind](inter_feat) + self.remap_convs[ind](out_feat)
    return self.inters[ind](self.relu(inter_feat))


def _hourglass_ae_update(self, ind, inter_feat, out_feat, hourglass_feat):
    """The same for mmpose ``HourglassAENet``."""
    return inter_feat + self.remap_out_convs[ind](out_feat) + self.remap_feature_convs[ind](hourglass_feat)


def _hourglass_step(self, i, unit, s, update):
    inter_feat = s.x[0] if i > 0 else s.x          # after unit i - 1 the cut list is [inter_feat, out_feat]
    hourglass_feat = unit(inter_feat)
    out_feat = self.out_convs[i](hourglass_feat)
    if i < self.num_stacks - 1:
        s.x = [update(self, i, inter_feat, out_feat, hourglass_feat), out_feat]
    else:
        s.x = [out_feat]


class NamedBlocksSplitMixin(StageLoopSplitMixin):
    """mmdet ``Darknet``: no stem; the units are the modules named by ``self.cr_blocks`` (``conv1`` first, then
    ``conv_res_block1..``), so cut 1 is after ``conv1``. Output stages are ``out_indices`` over that list."""

    def _split_units(self):
        return _named(self, self.cr_blocks)


class FeatureOpsSplitMixin(StageLoopSplitMixin):
    """mmdet ``SSDVGG``: the units are the single ops of the ``self.features`` Sequential (convs, ReLUs, pools,
    the dilated tail added by SSDVGG), and the output stages are ``out_feature_indices`` over those ops. As the
    forward, a bare tensor is returned when only one op is an output."""

    def _split_units(self):
        return list(self.features)

    def _split_is_out(self, i):
        return i in self.out_feature_indices

    def _split_return(self, outs):
        return outs[0] if len(outs) == 1 else tuple(outs)


class VGGSplitMixin(StageLoopSplitMixin):
    """mmpretrain and mmpose ``VGG`` (the same forward text). Unit ``i`` is stage ``i``: the ops of ``features``
    in ``range(*self.range_sub_modules[i])``. When ``num_classes > 0`` the forward ends with ``x.view(N, -1)`` and
    ``classifier`` and appends that result as one more output, whatever ``out_indices`` says; here that is one
    extra unit after the stages, always an output stage. Cut ``len(stages) + 1`` is therefore a cut after the
    classifier (the logits)."""

    def _split_units(self):
        units = [getattr(self, self.module_name)[lo:hi] for lo, hi in self.range_sub_modules]
        if self.num_classes > 0:
            units.append(self.classifier)
        return units

    def _split_step(self, i, unit, s):
        if i < len(self.stage_blocks):
            s.x = unit(s.x)                    # a slice of the Sequential runs its ops in order
        else:
            x = s.x.view(s.x.size(0), -1)
            s.x = unit(x)

    def _split_is_out(self, i):
        return i in self.out_indices if i < len(self.stage_blocks) else True


class AlexNetSplitMixin(StageLoopSplitMixin):
    """mmpretrain and mmpose ``AlexNet`` (the same forward text): the units are the ops of ``features``; when
    ``num_classes > 0`` the classifier is one more unit, run on ``x.view(N, 256 * 6 * 6)``. The forward returns
    ``(x,)``, so only the last unit is an output stage."""

    def _split_units(self):
        units = list(self.features)
        if self.num_classes > 0:
            units.append(self.classifier)
        return units

    def _split_step(self, i, unit, s):
        if unit is getattr(self, 'classifier', None):
            s.x = unit(s.x.view(s.x.size(0), 256 * 6 * 6))
        else:
            s.x = unit(s.x)

    def _split_is_out(self, i):
        return i == len(self._split_units()) - 1


class StemStagesSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``ConvMixer`` and ``CSPNet`` (so ``CSPDarkNet``, ``CSPResNet`` and ``CSPResNeXt``, which inherit
    ``CSPNet.forward``): ``self.stem``, then ``self.stages`` (a Sequential). ``out_indices`` count the stages, not
    the stem."""

    def _split_stem(self, s):
        s.x = self.stem(s.x)

    def _split_units(self):
        return list(self.stages)


class DenseNetSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``DenseNet``: ``stem``, then per stage ``stages[i]`` followed by ``transitions[i]`` (the last
    transition is a norm and an activation); the output of stage ``i`` is taken after its transition. One unit is
    a stage and its transition."""

    def _split_stem(self, s):
        s.x = self.stem(s.x)

    def _split_units(self):
        return list(self.stages)

    def _split_step(self, i, unit, s):
        s.x = self.transitions[i](unit(s.x))


class MobileViTSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``MobileViT``: ``stem``, then ``self.layers``; the last layer is followed by ``conv_1x1_exp``
    before the output check, so that conv is part of the last unit."""

    def _split_stem(self, s):
        s.x = self.stem(s.x)

    def _split_units(self):
        return list(self.layers)

    def _split_step(self, i, unit, s):
        x = unit(s.x)
        if i == len(self.layers) - 1:
            x = self.conv_1x1_exp(x)
        s.x = x


class RepVGGSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``RepVGG``: ``stem``, then the stages named by ``self.stages``; ``ppf`` (an Identity unless
    ``add_ppf``) runs after the last stage, before the output check, so it is part of the last unit."""

    def _split_stem(self, s):
        s.x = self.stem(s.x)

    def _split_units(self):
        return _named(self, self.stages)

    def _split_step(self, i, unit, s):
        x = unit(s.x)
        if i + 1 == len(self.stages):
            x = self.ppf(x)
        s.x = x


class RepLKNetSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``RepLKNet`` (its ``forward`` is ``tuple(forward_features(x))``).

    Stem: ``stem[0]``, then the rest of ``stem`` one by one (through ``checkpoint`` when ``with_cp``). The forward
    is ``stage i``, the output ``stages[i].norm(x)`` taken BEFORE the transition, then ``transitions[i]``. A cut
    cannot sit after the transition and still rebuild that output, so the unit boundary is moved: unit ``i`` is
    ``transitions[i - 1]`` (none for unit 0) followed by ``stages[i]``. The ops run in the forward's order; cut ``k``
    is after stage ``k - 1`` and carries that stage's raw output (the norm is re-applied by the backend), exactly
    the numbering of ``out_indices``."""

    def _split_stem(self, s):
        from torch.utils import checkpoint
        x = self.stem[0](s.x)
        for stem_layer in self.stem[1:]:
            if self.with_cp:
                x = checkpoint.checkpoint(stem_layer, x)
            else:
                x = stem_layer(x)
        s.x = x

    def _split_units(self):
        return list(self.stages)

    def _split_step(self, i, unit, s):
        x = s.x
        if i > 0:
            x = self.transitions[i - 1](x)
        s.x = unit(x)

    def _split_post(self, i, s):
        return self.stages[i].norm(s.x)


class DLANetSplitMixin(StageLoopSplitMixin):
    """mmdet3d ``DLANet``: ``base_layer``, then ``level0 .. level{num_levels - 1}``."""

    def _split_stem(self, s):
        s.x = self.base_layer(s.x)

    def _split_units(self):
        return [getattr(self, f'level{i}') for i in range(self.num_levels)]


class SECONDSplitMixin(StageLoopSplitMixin):
    """mmdet3d ``SECOND`` (a 2-D BEV backbone): the units are ``self.blocks`` and every block's output is returned
    (the class has no ``out_indices``)."""

    def _split_units(self):
        return list(self.blocks)

    def _split_is_out(self, i):
        return True


class ResLayersSplitMixin(StageLoopSplitMixin):
    """mmdet3d ``NoStemRegNet``: RegNet's loop over ``self.res_layers`` without the stem (the voxel encoder is
    the stem); it has its own forward, so it has its own row."""

    def _split_units(self):
        return _named(self, self.res_layers)


class HourglassSplitMixin(StageLoopSplitMixin):
    """mmdet and mmpose ``HourglassNet`` (the same forward text). One unit per stack; ``stem`` is the stem.

    Stack ``k`` runs ``hourglass_modules[k]`` then ``out_convs[k]`` on the stack's input ``inter_feat``; the output
    ``out_feat`` of EVERY stack is returned (a list). Between stacks the forward rebuilds ``inter_feat`` from the
    stack's own input and its ``out_feat`` (``conv1x1s`` + ``remap_convs``, ``relu``, ``inters``); that update is
    the last part of the step of the stack that made it, and is skipped after the last stack.

    The cut "tensor" is a LIST: ``[inter_feat, out_feat]`` after a stack that has a successor, ``[out_feat]`` after
    the last. ``out_feat`` of the stack just before the cut cannot ride in ``outs`` (the driver adds a stage's
    output only after the cut check), and it cannot be recomputed from ``inter_feat``, so it is carried in the cut
    list; the outputs of the stacks before it do ride in ``outs``. ``_split_post`` takes it from the list's end."""

    def _split_stem(self, s):
        s.x = self.stem(s.x)

    def _split_units(self):
        return list(self.hourglass_modules)

    def _split_step(self, i, unit, s):
        _hourglass_step(self, i, unit, s, _hourglass_update)

    def _split_post(self, i, s):
        return s.x[-1]

    def _split_is_out(self, i):
        return True

    def _split_return(self, outs):
        return outs


class HourglassAESplitMixin(HourglassSplitMixin):
    """mmpose ``HourglassAENet``: as ``HourglassSplitMixin``, but the update between stacks adds the stack's input,
    the remapped ``out_feat`` and the remapped ``hourglass_feat`` (in that order, left to right):
    ``inter_feat + remap_out_convs[k](out_feat) + remap_feature_convs[k](hourglass_feat)``, with no activation."""

    def _split_step(self, i, unit, s):
        _hourglass_step(self, i, unit, s, _hourglass_ae_update)


ROWS = [
    ('mmdet.models.backbones.darknet', 'Darknet', NamedBlocksSplitMixin),
    ('mmdet.models.backbones.ssd_vgg', 'SSDVGG', FeatureOpsSplitMixin),
    ('mmpretrain.models.backbones.vgg', 'VGG', VGGSplitMixin),
    ('mmpose.models.backbones.vgg', 'VGG', VGGSplitMixin),
    ('mmpretrain.models.backbones.alexnet', 'AlexNet', AlexNetSplitMixin),
    ('mmpose.models.backbones.alexnet', 'AlexNet', AlexNetSplitMixin),
    ('mmpretrain.models.backbones.densenet', 'DenseNet', DenseNetSplitMixin),
    ('mmpretrain.models.backbones.convmixer', 'ConvMixer', StemStagesSplitMixin),
    ('mmpretrain.models.backbones.cspnet', 'CSPNet', StemStagesSplitMixin),
    ('mmpretrain.models.backbones.mobilevit', 'MobileViT', MobileViTSplitMixin),
    ('mmpretrain.models.backbones.repvgg', 'RepVGG', RepVGGSplitMixin),
    ('mmpretrain.models.backbones.replknet', 'RepLKNet', RepLKNetSplitMixin),
    ('mmdet3d.models.backbones.dla', 'DLANet', DLANetSplitMixin),
    ('mmdet3d.models.backbones.second', 'SECOND', SECONDSplitMixin),
    ('mmdet3d.models.backbones.nostem_regnet', 'NoStemRegNet', ResLayersSplitMixin),
    ('mmdet.models.backbones.hourglass', 'HourglassNet', HourglassSplitMixin),
    ('mmpose.models.backbones.hourglass', 'HourglassNet', HourglassSplitMixin),
    ('mmpose.models.backbones.hourglass_ae', 'HourglassAENet', HourglassAESplitMixin),
]
