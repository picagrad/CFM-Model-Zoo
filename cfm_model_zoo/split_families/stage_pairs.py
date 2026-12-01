"""Stage loops whose unit is a pair or a whole stage: two parallel module lists stepped together (a downsample and
a stage), one flat list of token-mixer stages, stage lists with the downsample inside each stage, and stages that
each embed their own patches from an NCHW tensor.

Every forward here reads ``outs = []``, a loop, an ``if i in <out indices>`` check and a return; the mixins differ
in the unit, in a fixed op at one position and in what an output stage appends. Table of the mixins:

===========================  ===================================  ======================  ==================
mixin                        unit (one cut point after it)        stem                    returns
===========================  ===================================  ======================  ==================
ConvNeXtSplitMixin           ``downsample_layers[i]`` then        none                    a tuple
                             ``stages[i]``
HorNetSplitMixin             the same, 4 pairs; the stage runs    none                    a tuple
                             through ``checkpoint_sequential``
                             when ``with_cp``
EdgeNeXtSplitMixin           the same; ``pos_embed`` is added     none                    a tuple
                             after pair 0 when it is set
RepMLPNetSplitMixin          ``stages[i]`` then                   size assert,            a tuple
                             ``downsample_layers[i]`` (not the    ``patch_embed``
                             last)
PoolFormerSplitMixin         one entry of ``self.network``        ``patch_embed``         a tuple
EfficientFormerSplitMixin    one entry of ``self.network``        ``patch_embed``         a tuple
VigSplitMixin                one entry of ``self.blocks``         ``stem`` + ``pos_embed``  a tuple
PyramidVigSplitMixin         one entry of ``self.stages``         ``stem`` + ``pos_embed``  a tuple
PVTSplitMixin                one ``self.layers[i]`` (embed,       none                    a list
                             blocks, norm, to NCHW)
MiTSplitMixin                the same (mmseg's reshape helper)    none                    a list
PCPVTSplitMixin              patch embed, position encodings,     none                    a tuple
                             blocks (mmseg ``PCPVT``)
PCPVTPretrainSplitMixin      the same (mmpretrain ``PCPVT``)      none                    a tuple
MSCANSplitMixin              ``block{i+1}`` with its patch        none                    a list
                             embed and norm; every stage is an
                             output
VANSplitMixin                ``blocks{i+1}`` with its patch       none                    a tuple
                             embed and norm
LeViTSplitMixin              one entry of ``self.stages``         ``patch_embed``         a tuple
TinyViTSplitMixin            one entry of ``self.stages`` (its    ``patch_embed``         a tuple
                             downsample is inside it)
===========================  ===================================  ======================  ==================

Where the output of a stage is not the raw main tensor, ``_split_post`` builds it, so the cut tensor is always the
raw tensor a codec compresses and the backend rebuilds the output from it (ConvNeXt's per-stage norm and global
pooling, TinyViT's token reshape, LeViT's reshape).

Classes that inherit one of these forwards need no row: ``PyramidVisionTransformerV2`` (mmdet, mmpose) runs
``PyramidVisionTransformer.forward`` and ``SVT`` (mmseg, mmpretrain) runs ``PCPVT.forward``.

Not split here: mmpretrain's ``SparseConvNeXt``. Its blocks multiply by the active map ``SparseHelper._cur_active``,
a global that only SparK pretraining sets; without it the forward fails (``None.shape``), and the mask is a second
per-sample tensor that would have to cross every cut. It is not a backbone of any released task model.
"""
from .driver import StageLoopSplitMixin


def _nlc_to_nchw(x, hw_shape, contiguous):
    """The ``nlc_to_nchw`` of mmdet and mmpose (``contiguous=True``) or of mmseg (``False``): the same ops."""
    H, W = hw_shape
    assert len(x.shape) == 3
    B, L, C = x.shape
    assert L == H * W, 'The seq_len does not match H, W'
    x = x.transpose(1, 2).reshape(B, C, H, W)
    return x.contiguous() if contiguous else x


# ---- two parallel lists: downsample_layers[i] then stages[i] ----
class _DownsampleStagePairSplitMixin(StageLoopSplitMixin):
    """The unit is ``stages[i]`` preceded by ``downsample_layers[i]``; cut ``k`` is after pair ``k - 1`` and carries
    that pair's raw output (the per-stage norm is applied by ``_split_post``)."""

    def _split_units(self):
        return list(self.stages)

    def _split_step(self, i, unit, s):
        s.x = unit(self.downsample_layers[i](s.x))


class ConvNeXtSplitMixin(_DownsampleStagePairSplitMixin):
    """mmpretrain ``ConvNeXt``. An output stage appends ``norm{i}`` of the stage output, or, with
    ``gap_before_final_norm``, ``norm{i}`` of its global average (kept as (N, C, 1, 1)) flattened to (N, C)."""

    def _split_post(self, i, s):
        norm_layer = getattr(self, f'norm{i}')
        if self.gap_before_final_norm:
            gap = s.x.mean([-2, -1], keepdim=True)
            return norm_layer(gap).flatten(1)
        return norm_layer(s.x)


class HorNetSplitMixin(_DownsampleStagePairSplitMixin):
    """mmpretrain ``HorNet``: ConvNeXt's loop over exactly 4 pairs (``range(4)``), with the stage run through
    ``checkpoint_sequential`` when ``with_cp``. The output is ``norm{i}(x).contiguous()``."""

    def _split_units(self):
        return [self.stages[i] for i in range(4)]

    def _split_step(self, i, unit, s):
        import torch.utils.checkpoint as checkpoint
        x = self.downsample_layers[i](s.x)
        if self.with_cp:
            x = checkpoint.checkpoint_sequential(self.stages[i], len(self.stages[i]), x)
        else:
            x = self.stages[i](x)
        s.x = x

    def _split_post(self, i, s):
        norm_layer = getattr(self, f'norm{i}')
        if self.gap_before_final_norm:
            gap = s.x.mean([-2, -1], keepdim=True)
            return norm_layer(gap).flatten(1)
        return norm_layer(s.x).contiguous()


class EdgeNeXtSplitMixin(_DownsampleStagePairSplitMixin):
    """mmpretrain ``EdgeNeXt``: ConvNeXt's loop, and after pair 0, when ``pos_embed`` is set, ``x += pos_embed((B, H,
    W))`` -- part of step 0, so the cut tensor after pair 0 already has it. The output is ``norm{i}(x).contiguous()``,
    with the global average flattened BEFORE the norm in the pooled case (``norm(gap.flatten(1))``)."""

    def _split_step(self, i, unit, s):
        x = unit(self.downsample_layers[i](s.x))
        if self.pos_embed and i == 0:
            B, _, H, W = x.shape
            x += self.pos_embed((B, H, W))
        s.x = x

    def _split_post(self, i, s):
        norm_layer = getattr(self, f'norm{i}')
        if self.gap_before_final_norm:
            gap = s.x.mean([-2, -1], keepdim=True)
            return norm_layer(gap.flatten(1))
        return norm_layer(s.x).contiguous()


class RepMLPNetSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``RepMLPNet`` (its option is spelt ``out_indice``). Stem: the fixed-size assert, then
    ``patch_embed`` (its out_size is dropped). Unit ``i`` is ``stages[i]`` then, except for the last stage,
    ``downsample_layers[i]``; the output is taken AFTER the downsample, so cut ``k`` carries the downsampled
    tensor. The last stage's output goes through ``final_norm``."""

    def _split_stem(self, s):
        assert s.x.shape[2:] == self.img_size, \
            "The Rep-MLP doesn't support dynamic input shape. " \
            f'Please input images with shape {self.img_size}'
        s.x, _ = self.patch_embed(s.x)

    def _split_units(self):
        return list(self.stages)

    def _split_step(self, i, unit, s):
        x = unit(s.x)
        if i < len(self.stages) - 1:
            x = self.downsample_layers[i](x)
        s.x = x

    def _split_is_out(self, i):
        return i in self.out_indice

    def _split_post(self, i, s):
        if self.final_norm and i == len(self.stages) - 1:
            return self.final_norm(s.x)
        return s.x


# ---- one flat list in forward_tokens ----
class PoolFormerSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``PoolFormer`` and ``RIFormer`` (the same forward text; ``forward`` is ``patch_embed`` then
    ``forward_tokens``). The units are the entries of ``self.network``: the stages and the downsamples between them
    alternate, each its own entry (7 for four stages), numbered as ``out_indices`` number them. The output is
    ``norm{i}`` of the entry's output."""

    def _split_stem(self, s):
        s.x = self.patch_embed(s.x)

    def _split_units(self):
        return list(self.network)

    def _split_post(self, i, s):
        return getattr(self, f'norm{i}')(s.x)


class EfficientFormerSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``EfficientFormer``: ``patch_embed``, then the four stages of ``self.network``; in the last stage
    (``vit_num > 0``) a ``Flat()`` turns the tensor into (N, L, C). The output of the last stage reshapes that to
    (N, C, H, W) with ``H, W`` read from the tensor BEFORE the last stage (halved when the stage downsamples), or
    permutes it back to (N, C, L) after a LayerNorm. The last unit therefore records ``(H, W)`` in ``aux['hw']``
    before it runs (a backend resuming before it re-records it; one resuming after it gets it from the frontend)."""

    def _split_stem(self, s):
        s.x = self.patch_embed(s.x)

    def _split_units(self):
        return list(self.network)

    def _split_step(self, i, unit, s):
        if i == len(self.network) - 1:
            _, _, H, W = s.x.shape
            if self.downsamples[i]:
                H, W = H // 2, W // 2
            s.aux['hw'] = (H, W)
        s.x = unit(s.x)

    def _split_post(self, i, s):
        x = s.x
        norm_layer = getattr(self, f'norm{i}')
        if i == len(self.network) - 1 and x.dim() == 3:
            if self.reshape_last_feat:
                H, W = s.aux['hw']
                x = x.permute((0, 2, 1)).reshape(x.shape[0], -1, H, W)
                x_out = norm_layer(x)
            else:
                x_out = norm_layer(x).permute((0, 2, 1))
        else:
            x_out = norm_layer(x)
        return x_out.contiguous()


# ---- stage lists with the downsample inside each stage ----
class VigSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``Vig``: ``stem(x) + pos_embed``, then ``self.blocks``, one Sequential per block (the graph is
    built inside each block, so nothing but the tensor crosses a cut)."""

    def _split_stem(self, s):
        s.x = self.stem(s.x) + self.pos_embed

    def _split_units(self):
        return list(self.blocks)


class PyramidVigSplitMixin(VigSplitMixin):
    """mmpretrain ``PyramidVig``: as ``Vig`` but over ``self.stages`` (each stage holds its own downsample)."""

    def _split_units(self):
        return list(self.stages)


# ---- per-stage patch embed: every stage re-embeds an NCHW tensor ----
def _pvt_step(self, unit, s, contiguous):
    """``x, hw = layer[0](x)``, the blocks ``layer[1]`` on ``(x, hw)``, the norm ``layer[2]``, back to NCHW. The
    shape ``hw`` never leaves the step: the next stage embeds the NCHW tensor again."""
    x, hw_shape = unit[0](s.x)
    for block in unit[1]:
        x = block(x, hw_shape)
    x = unit[2](x)
    s.x = _nlc_to_nchw(x, hw_shape, contiguous)


class PVTSplitMixin(StageLoopSplitMixin):
    """mmdet and mmpose ``PyramidVisionTransformer`` (the same forward text; V2 inherits it). A unit is one entry
    of ``self.layers``: ``[patch embed, blocks, norm]``. Every stage is run on an NCHW tensor and returns one; the
    outputs come back in a list."""

    def _split_units(self):
        return list(self.layers)

    def _split_step(self, i, unit, s):
        _pvt_step(self, unit, s, True)

    def _split_return(self, outs):
        return outs


class MiTSplitMixin(PVTSplitMixin):
    """mmseg ``MixVisionTransformer``: the PVT loop with mmseg's ``nlc_to_nchw`` (the same ops, no ``.contiguous()``
    after the reshape)."""

    def _split_step(self, i, unit, s):
        _pvt_step(self, unit, s, False)


class PCPVTSplitMixin(StageLoopSplitMixin):
    """mmseg ``PCPVT`` (``SVT`` inherits it). Unit ``i``: ``patch_embeds[i]``, ``position_encoding_drops[i]``, the
    blocks ``layers[i]`` with ``position_encodings[i]`` applied after block 0, ``norm_list[i]`` when
    ``norm_after_stage``, then the reshape to NCHW with the batch size and ``(h, w)`` of this stage's embed."""

    def _split_units(self):
        return list(self.layers)

    def _split_step(self, i, unit, s):
        b = s.x.shape[0]
        x, hw_shape = self.patch_embeds[i](s.x)
        h, w = hw_shape
        x = self.position_encoding_drops[i](x)
        for j, blk in enumerate(unit):
            x = blk(x, hw_shape)
            if j == 0:
                x = self.position_encodings[i](x, hw_shape)
        if self.norm_after_stage:
            x = self.norm_list[i](x)
        s.x = x.reshape(b, h, w, -1).permute(0, 3, 1, 2).contiguous()


class PCPVTPretrainSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``PCPVT`` (``SVT`` inherits it): as the mmseg one over ``self.stages``, with ``norm_after_stage{i}``
    applied to every stage (an identity where the stage has none)."""

    def _split_units(self):
        return list(self.stages)

    def _split_step(self, i, unit, s):
        b = s.x.shape[0]
        x, hw_shape = self.patch_embeds[i](s.x)
        h, w = hw_shape
        x = self.position_encoding_drops[i](x)
        for j, blk in enumerate(unit):
            x = blk(x, hw_shape)
            if j == 0:
                x = self.position_encodings[i](x, hw_shape)
        norm_layer = getattr(self, f'norm_after_stage{i}')
        x = norm_layer(x)
        s.x = x.reshape(b, h, w, -1).permute(0, 3, 1, 2).contiguous()


class MSCANSplitMixin(StageLoopSplitMixin):
    """mmseg ``MSCAN``: no ``out_indices``; every stage's NCHW output is returned, in a list. Unit ``i`` is
    ``block{i+1}``, run after ``patch_embed{i+1}`` (which returns ``x, H, W``) with ``(x, H, W)`` given to every block,
    and followed by ``norm{i+1}`` and the reshape to NCHW."""

    def _split_units(self):
        return [getattr(self, f'block{i + 1}') for i in range(self.num_stages)]

    def _split_step(self, i, unit, s):
        B = s.x.shape[0]
        x, H, W = getattr(self, f'patch_embed{i + 1}')(s.x)
        for blk in unit:
            x = blk(x, H, W)
        x = getattr(self, f'norm{i + 1}')(x)
        s.x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

    def _split_is_out(self, i):
        return True

    def _split_return(self, outs):
        return outs


class VANSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``VAN``: unit ``i`` is ``blocks{i+1}`` after ``patch_embed{i+1}``, then flatten, ``norm{i+1}`` and
    the reshape to NCHW with the last block's ``out_channels``."""

    def _split_units(self):
        return [getattr(self, f'blocks{i + 1}') for i in range(self.num_stages)]

    def _split_step(self, i, unit, s):
        x, hw_shape = getattr(self, f'patch_embed{i + 1}')(s.x)
        for block in unit:
            x = block(x)
        x = x.flatten(2).transpose(1, 2)
        x = getattr(self, f'norm{i + 1}')(x)
        s.x = x.reshape(-1, *hw_shape, block.out_channels).permute(0, 3, 1, 2).contiguous()


class LeViTSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``LeViT``: ``patch_embed``, flatten to (B, L, C), then ``self.stages``. The output of stage ``i`` is
    reshaped to (B, C, r, r) with ``r = self.resolutions[i]`` (the class's fixed resolutions: it only runs at its
    ``img_size``)."""

    def _split_stem(self, s):
        x = self.patch_embed(s.x)
        s.x = x.flatten(2).transpose(1, 2)

    def _split_units(self):
        return list(self.stages)

    def _split_post(self, i, s):
        B, _, C = s.x.shape
        out = s.x.reshape(B, self.resolutions[i], self.resolutions[i], C)
        return out.permute(0, 3, 1, 2).contiguous()


class TinyViTSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``TinyViT``: ``patch_embed``, then ``self.stages``; a stage's output is taken after its own
    downsample (inside the stage), so the cut tensor is (B, L, C) from stage 1 on. An output stage appends
    ``norm{i}`` of the global average over tokens, or of the tokens reshaped with ``stage.resolution`` to (B, C, H,
    W)."""

    def _split_stem(self, s):
        s.x = self.patch_embed(s.x)

    def _split_units(self):
        return list(self.stages)

    def _split_post(self, i, s):
        norm_layer = getattr(self, f'norm{i}')
        if self.gap_before_final_norm:
            return norm_layer(s.x.mean(1))
        out = norm_layer(s.x)
        B, L, C = out.shape
        out = out.view(B, *self.stages[i].resolution, C)
        return out.permute(0, 3, 1, 2)


ROWS = [
    ('mmpretrain.models.backbones.convnext', 'ConvNeXt', ConvNeXtSplitMixin),
    ('mmpretrain.models.backbones.hornet', 'HorNet', HorNetSplitMixin),
    ('mmpretrain.models.backbones.edgenext', 'EdgeNeXt', EdgeNeXtSplitMixin),
    ('mmpretrain.models.backbones.repmlp', 'RepMLPNet', RepMLPNetSplitMixin),
    ('mmpretrain.models.backbones.poolformer', 'PoolFormer', PoolFormerSplitMixin),
    ('mmpretrain.models.backbones.riformer', 'RIFormer', PoolFormerSplitMixin),
    ('mmpretrain.models.backbones.efficientformer', 'EfficientFormer', EfficientFormerSplitMixin),
    ('mmpretrain.models.backbones.vig', 'Vig', VigSplitMixin),
    ('mmpretrain.models.backbones.vig', 'PyramidVig', PyramidVigSplitMixin),
    ('mmdet.models.backbones.pvt', 'PyramidVisionTransformer', PVTSplitMixin),
    ('mmpose.models.backbones.pvt', 'PyramidVisionTransformer', PVTSplitMixin),
    ('mmseg.models.backbones.mit', 'MixVisionTransformer', MiTSplitMixin),
    ('mmseg.models.backbones.twins', 'PCPVT', PCPVTSplitMixin),
    ('mmpretrain.models.backbones.twins', 'PCPVT', PCPVTPretrainSplitMixin),
    ('mmseg.models.backbones.mscan', 'MSCAN', MSCANSplitMixin),
    ('mmpretrain.models.backbones.van', 'VAN', VANSplitMixin),
    ('mmpretrain.models.backbones.levit', 'LeViT', LeViTSplitMixin),
    ('mmpretrain.models.backbones.tinyvit', 'TinyViT', TinyViTSplitMixin),
]
