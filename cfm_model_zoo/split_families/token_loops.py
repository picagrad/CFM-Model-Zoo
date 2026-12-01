"""Token loops that carry a shape or other small state across the cut: Swin-like hierarchies (the patch grid ``hw``
in ``aux``), MViT (flat blocks, the output norm written back into the carried tokens), the other transformer loops
whose forward is not mmpretrain ``VisionTransformer``'s, and the keypoint / skeleton-graph loops.

The cut tensor is always the raw main tensor a codec compresses, with the sample on dim 0; what ``forward`` builds
from it for an output stage (norm, reshape to a feature map) is ``_split_post``, so the backend rebuilds every
output from the cut tensor. ``aux`` carries only ints and shape tuples (a patch grid, a frame count).

Swin-like loops (``out_after_downsample`` False, the default): the forward takes the output of stage ``i`` BEFORE
that stage's downsample, then downsamples. So the unit is "the previous stage's downsample, then this stage's
blocks": the downsample of stage ``i - 1`` moves to the start of step ``i``. The ops run in the same order on the
same values; only the place a cut can fall changes (before the downsample, where the output is taken).
"""
from .driver import StageLoopSplitMixin
from .vit_like import MMPretrainViTSplitMixin


# ============================ Swin-like hierarchies: tokens + a patch grid ============================
class MMPretrainSwinSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``SwinTransformer`` (and ``SimMIMSwinTransformer`` without a mask, which runs this forward).

    stem: patch_embed -> (+ resized absolute position embedding) -> drop_after_pos; ``hw`` in ``aux``.
    unit ``i`` = ``stages[i]``; with ``out_after_downsample`` the stage downsamples inside (``do_downsample=True``)
    and the cut tensor is the downsampled one, otherwise step ``i`` first applies ``stages[i - 1].downsample`` (see
    the module docstring) and runs the stage without it. post: ``norm{i}`` -> view (B, H, W, C) -> permute NCHW."""

    def _split_stem(self, s):
        from mmpretrain.models.utils import resize_pos_embed
        x, hw = self.patch_embed(s.x)
        if self.use_abs_pos_embed:
            x = x + resize_pos_embed(self.absolute_pos_embed, self.patch_resolution, hw,
                                     self.interpolate_mode, self.num_extra_tokens)
        s.x = self.drop_after_pos(x)
        s.aux['hw'] = tuple(hw)

    def _split_units(self):
        return list(self.stages)

    def _split_step(self, i, stage, s):
        hw = s.aux['hw']
        if i > 0 and not self.out_after_downsample and self.stages[i - 1].downsample is not None:
            s.x, hw = self.stages[i - 1].downsample(s.x, hw)
        s.x, hw = stage(s.x, hw, do_downsample=self.out_after_downsample)
        s.aux['hw'] = tuple(hw)

    def _split_post(self, i, s):
        out = getattr(self, f'norm{i}')(s.x)
        return out.view(-1, *s.aux['hw'], self.num_features[i]).permute(0, 3, 1, 2).contiguous()


class MMPretrainDaViTSplitMixin(MMPretrainSwinSplitMixin):
    """mmpretrain ``DaViT``: the Swin loop and post, with only ``patch_embed`` as the stem (no position embedding,
    no dropout)."""

    def _split_stem(self, s):
        x, hw = self.patch_embed(s.x)
        s.x = x
        s.aux['hw'] = tuple(hw)


class MMPretrainSwinV2SplitMixin(MMPretrainSwinSplitMixin):
    """mmpretrain ``SwinTransformerV2``: the downsample is at the START of each stage (inside the stage module), so
    the unit is the plain stage; the output is the stage's own output and ``norm{i}`` is shaped with
    ``stage.out_channels``."""

    def _split_step(self, i, stage, s):
        s.x, hw = stage(s.x, s.aux['hw'])
        s.aux['hw'] = tuple(hw)

    def _split_post(self, i, s):
        out = getattr(self, f'norm{i}')(s.x)
        return out.view(-1, *s.aux['hw'], self.stages[i].out_channels).permute(0, 3, 1, 2).contiguous()


class MMPretrainMixMIMSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``MixMIMTransformer`` (fixed input size; no ``out_indices``). stem: patch_embed ->
    + absolute_pos_embed -> drop_after_pos. unit = a ``MixMIMLayer`` (blocks and its own downsample, which uses the
    layer's fixed ``input_resolution``, so no grid crosses the cut). The only output is after the LAST layer:
    ``norm`` -> average pool over the tokens -> flatten, returned as a 1-tuple."""

    def _split_stem(self, s):
        x, _ = self.patch_embed(s.x)
        x = x + self.absolute_pos_embed
        s.x = self.drop_after_pos(x)

    def _split_units(self):
        return list(self.layers)

    def _split_step(self, i, layer, s):
        s.x = layer(s.x, attn_mask=None)

    def _split_is_out(self, i):
        return i == len(self.layers) - 1

    def _split_post(self, i, s):
        import torch
        x = self.norm(s.x)
        x = self.avgpool(x.transpose(1, 2))
        return torch.flatten(x, 1)


class MMPoseSwinSplitMixin(StageLoopSplitMixin):
    """mmpose ``SwinTransformer``: mmdet's Swin with a tuple return. Its stage returns the downsampled tokens AND
    the pre-downsample ones (the output), so, as for mmpretrain's Swin, the downsample of stage ``i - 1`` is run at
    the start of step ``i`` and the stage's blocks are stepped directly. stem: patch_embed -> (+ absolute_pos_embed,
    no resizing) -> drop_after_pos. post: ``norm{i}`` -> view (B, H, W, C) -> NCHW."""

    def _split_stem(self, s):
        x, hw = self.patch_embed(s.x)
        if self.use_abs_pos_embed:
            x = x + self.absolute_pos_embed
        s.x = self.drop_after_pos(x)
        s.aux['hw'] = tuple(hw)

    def _split_units(self):
        return list(self.stages)

    def _split_step(self, i, stage, s):
        hw = s.aux['hw']
        if i > 0 and self.stages[i - 1].downsample:
            s.x, hw = self.stages[i - 1].downsample(s.x, hw)
        for block in stage.blocks:
            s.x = block(s.x, hw)
        s.aux['hw'] = tuple(hw)

    def _split_post(self, i, s):
        out = getattr(self, f'norm{i}')(s.x)
        return out.view(-1, *s.aux['hw'], self.num_features[i]).permute(0, 3, 1, 2).contiguous()


class VideoSwinSplitMixin(StageLoopSplitMixin):
    """mmaction2 ``SwinTransformer3D`` (5-D, no grid carried: the tensor has it). The forward rearranges between
    (B, C, D, H, W) and (B, D, H, W, C) around every layer; the cut tensor is kept in the (B, C, D, H, W) form the
    forward also has between layers, so a codec sees channels first. unit ``i`` = ``layers[i]``: step ``i`` first
    applies ``layers[i - 1].downsample`` (to the (B, D, H, W, C) form) unless ``out_after_downsample``, then runs
    the layer on ``x.contiguous()`` and rearranges to channels first (also after the last layer, where the forward
    leaves it channels last; ``_split_post`` rearranges back). post: ``norm{i}`` on channels last -> channels first.
    The return is the bare tensor when only one stage is an output, as the forward's."""

    def _split_stem(self, s):
        s.x = self.pos_drop(self.patch_embed(s.x))

    def _split_units(self):
        return list(self.layers)

    def _split_step(self, i, layer, s):
        from einops import rearrange
        x = s.x
        if i > 0 and not self.out_after_downsample and self.layers[i - 1].downsample is not None:
            x = rearrange(x, 'b c d h w -> b d h w c')
            x = self.layers[i - 1].downsample(x)
            x = rearrange(x, 'b d h w c -> b c d h w')
        x = layer(x.contiguous(), do_downsample=self.out_after_downsample)
        s.x = rearrange(x, 'b d h w c -> b c d h w')

    def _split_post(self, i, s):
        from einops import rearrange
        x = rearrange(s.x, 'b c d h w -> b d h w c')
        out = getattr(self, f'norm{i}')(x)
        return rearrange(out, 'b d h w c -> b c d h w').contiguous()

    def _split_return(self, outs):
        if len(outs) == 1:
            return outs[0]
        return tuple(outs)


# ============================ MViT: flat blocks, stage ends are the outputs ============================
class MMPretrainMViTSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``MViT``. The unit is one block (``self.blocks``); a stage ends at the blocks in
    ``stage_indices``. The output norm of a stage in ``out_scales`` is WRITTEN BACK into the carried tokens (the
    forward does ``x = norm(x)`` and goes on), so it is part of that block's step and the cut tensor after it is
    already normed. An output is that tensor reshaped to (B, C, H, W) (the grid of the block's own output, in
    ``aux``). Cut points count blocks."""

    def _split_stem(self, s):
        from mmpretrain.models.utils import resize_pos_embed
        x, hw = self.patch_embed(s.x)
        if self.use_abs_pos_embed:
            x = x + resize_pos_embed(self.pos_embed, self.patch_resolution, hw, mode=self.interpolate_mode,
                                     num_extra_tokens=self.num_extra_tokens)
        s.x = x
        s.aux['hw'] = tuple(hw)

    def _split_units(self):
        return list(self.blocks)

    def _split_is_out(self, i):
        return i in self.stage_indices and self.stage_indices[i] in self.out_scales

    def _split_step(self, i, block, s):
        s.x, hw = block(s.x, s.aux['hw'])
        s.aux['hw'] = tuple(hw)
        if self._split_is_out(i):
            s.x = getattr(self, f'norm{self.stage_indices[i]}')(s.x)

    def _split_post(self, i, s):
        B, _, C = s.x.shape
        return s.x.transpose(1, 2).reshape(B, C, *s.aux['hw']).contiguous()


class VideoMViTSplitMixin(MMPretrainMViTSplitMixin):
    """mmaction2 ``MViT`` (3-D grid ``(T, H, W)`` in ``aux``): the same blocks and write-back norm, with a class
    token. stem: patch_embed -> class token first -> (+ resized position embedding) -> drop it again when
    ``not with_cls_token``. An output is the patch tokens as (B, C, T, H, W), and with ``output_cls_token``
    ``[patch_token, cls_token]`` (a list, as the forward appends)."""

    def _split_stem(self, s):
        import torch
        from mmaction.models.backbones.mvit import resize_pos_embed     # its own 3-D version, not mmpretrain's
        B = s.x.shape[0]
        x, hw = self.patch_embed(s.x)
        x = torch.cat((self.cls_token.expand(B, -1, -1), x), dim=1)
        if self.use_abs_pos_embed:
            x = x + resize_pos_embed(self.pos_embed, self.patch_resolution, hw, mode=self.interpolate_mode,
                                     num_extra_tokens=self.num_extra_tokens)
        if not self.with_cls_token:
            x = x[:, 1:]
        s.x = x
        s.aux['hw'] = tuple(hw)

    def _split_post(self, i, s):
        B, _, C = s.x.shape
        tokens = s.x.transpose(1, 2)
        hw = s.aux['hw']
        if self.with_cls_token:
            patch_token = tokens[:, :, 1:].reshape(B, C, *hw)
            cls_token = tokens[:, :, 0]
        else:
            patch_token = tokens.reshape(B, C, *hw)
            cls_token = None
        return [patch_token, cls_token] if self.output_cls_token else patch_token



# ============================ transformer loops that are not mmpretrain VisionTransformer's ============================
class MMPretrainDeiTSplitMixin(MMPretrainViTSplitMixin):
    """mmpretrain ``DistilledVisionTransformer`` (DeiT): ViT's loop and output, with a distillation token after the
    class token (``[cls, dist, patches]``), the position embedding added AFTER the concatenation (the class's own
    ``resize_pos_embed`` method, with the class-token count) and no ``pre_norm``. Its ``_format_output`` returns
    ``(cls, dist)`` for the ``cls_token`` output."""

    def _split_stem(self, s):
        import torch
        B = s.x.shape[0]
        x, patch_resolution = self.patch_embed(s.x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        dist_token = self.dist_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, dist_token, x), dim=1)
        x = x + self.resize_pos_embed(self.pos_embed, self.patch_resolution, patch_resolution,
                                      mode=self.interpolate_mode, num_extra_tokens=self.num_extra_tokens)
        s.x = self.drop_after_pos(x)
        s.aux['hw'] = tuple(patch_resolution)


class MMPretrainDeiT3SplitMixin(MMPretrainViTSplitMixin):
    """mmpretrain ``DeiT3``: ViT's loop and output; the stem adds the position embedding to the PATCH tokens (no
    extra tokens), applies the dropout, and only then prepends the class token (when there is one)."""

    def _split_stem(self, s):
        import torch
        from mmpretrain.models.utils import resize_pos_embed
        B = s.x.shape[0]
        x, patch_resolution = self.patch_embed(s.x)
        x = x + resize_pos_embed(self.pos_embed, self.patch_resolution, patch_resolution,
                                 mode=self.interpolate_mode, num_extra_tokens=0)
        x = self.drop_after_pos(x)
        if self.cls_token is not None:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
        s.x = x
        s.aux['hw'] = tuple(patch_resolution)


class MMPretrainEVA02SplitMixin(MMPretrainViTSplitMixin):
    """mmpretrain ``ViTEVA02``: ViT's stem, final norm and output; every layer is also given the patch grid
    (``layer(x, patch_resolution)``), which crosses the cut in ``aux``."""

    def _split_step(self, i, layer, s):
        s.x = layer(s.x, s.aux['hw'])
        if i == len(self.layers) - 1 and self.final_norm:
            s.x = self.ln1(s.x)


class MMPretrainBEiTViTSplitMixin(MMPretrainViTSplitMixin):
    """mmpretrain ``BEiTViT``: ViT's final norm and its own ``_format_output`` (same text as ViT's). stem: patch_embed
    -> class token -> (+ resized absolute position embedding when there is one) -> drop_after_pos; no pre_norm.
    Every layer gets the shared relative position bias (``self.rel_pos_bias()``, None when it is not shared), which
    depends on the parameters only; it is recomputed at each step instead of crossing the cut."""

    def _split_stem(self, s):
        import torch
        from mmpretrain.models.utils import resize_pos_embed
        B = s.x.shape[0]
        x, patch_resolution = self.patch_embed(s.x)
        if self.cls_token is not None:
            cls_token = self.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_token, x), dim=1)
        if self.pos_embed is not None:
            x = x + resize_pos_embed(self.pos_embed, self.patch_resolution, patch_resolution,
                                     mode=self.interpolate_mode, num_extra_tokens=self.num_extra_tokens)
        s.x = self.drop_after_pos(x)
        s.aux['hw'] = tuple(patch_resolution)

    def _split_step(self, i, layer, s):
        rel_pos_bias = self.rel_pos_bias() if self.rel_pos_bias is not None else None
        s.x = layer(s.x, rel_pos_bias)
        if i == len(self.layers) - 1 and self.final_norm:
            s.x = self.ln1(s.x)


class MMPretrainT2TViTSplitMixin(MMPretrainViTSplitMixin):
    """mmpretrain ``T2T_ViT``: tokens-to-token stem (``tokens_to_token``, whose grid goes in ``aux``) -> class token
    -> + resized position embedding -> drop_after_pos. The layers are ``self.encoder`` and the final norm is
    ``self.norm``; the output is the class's own ``_format_output``."""

    def _split_stem(self, s):
        import torch
        from mmpretrain.models.utils import resize_pos_embed
        B = s.x.shape[0]
        x, patch_resolution = self.tokens_to_token(s.x)
        if self.cls_token is not None:
            cls_token = self.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_token, x), dim=1)
        x = x + resize_pos_embed(self.pos_embed, self.patch_resolution, patch_resolution,
                                 mode=self.interpolate_mode, num_extra_tokens=self.num_extra_tokens)
        s.x = self.drop_after_pos(x)
        s.aux['hw'] = tuple(patch_resolution)

    def _split_units(self):
        return list(self.encoder)

    def _split_step(self, i, layer, s):
        s.x = layer(s.x)
        if i == len(self.encoder) - 1 and self.final_norm:
            s.x = self.norm(s.x)


class MMPretrainViTSAMSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``ViTSAM``: tokens kept as a (B, H, W, C) map (no class token), so the cut tensor is (B, H, W, C).
    stem: patch_embed -> view (B, H, W, C) -> (+ resized absolute position embedding -> dropout). unit: a layer.
    post: permute to (B, C, H, W) -> ``channel_reduction`` when ``out_channels > 0`` -> the class's own
    ``_format_output`` (raw / featmap / average)."""

    def _split_stem(self, s):
        from mmpretrain.models.utils import resize_pos_embed
        B = s.x.shape[0]
        x, patch_resolution = self.patch_embed(s.x)
        x = x.view(B, patch_resolution[0], patch_resolution[1], self.embed_dims)
        if self.use_abs_pos:
            resized_pos_embed = resize_pos_embed(self.pos_embed.flatten(1, 2), self.patch_resolution,
                                                 patch_resolution, mode=self.interpolate_mode,
                                                 num_extra_tokens=0)
            x = x + resized_pos_embed.view(1, *patch_resolution, self.embed_dims)
            x = self.drop_after_pos(x)
        s.x = x

    def _split_units(self):
        return list(self.layers)

    def _split_post(self, i, s):
        x_reshape = s.x.permute(0, 3, 1, 2)
        if self.out_channels > 0:
            x_reshape = self.channel_reduction(x_reshape)
        return self._format_output(x_reshape)


class MMPretrainMlpMixerSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``MlpMixer`` (fixed input size). stem: the size assert, then patch_embed. unit: a mixer block;
    after the LAST block ``norm1`` runs whether or not it is an output. post: tokens transposed to (B, C, N)."""

    def _split_stem(self, s):
        assert s.x.shape[2:] == self.img_size, \
            "The MLP-Mixer doesn't support dynamic input shape. " \
            f'Please input images with shape {self.img_size}'
        s.x, _ = self.patch_embed(s.x)

    def _split_units(self):
        return list(self.layers)

    def _split_step(self, i, layer, s):
        s.x = layer(s.x)
        if i == len(self.layers) - 1:
            s.x = self.norm1(s.x)

    def _split_post(self, i, s):
        return s.x.transpose(1, 2)


def _hivit_first_loop(hivit):
    """The number of blocks in HiViT's first loop (``blocks[:-num_main_blocks]``)."""
    return len(hivit.blocks) - hivit.num_main_blocks


class MMPretrainHiViTSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``HiViT``: two loops over one flat block list, ``blocks[:-num_main_blocks]`` (5-D patch-grouped
    tokens, ending in patch merges) then ``blocks[-num_main_blocks:]`` (plain tokens). The units are numbered across
    both: unit ``j`` is ``blocks[j]``, and the loops meet at ``j = len(blocks) - num_main_blocks``. The forward tests
    ``i in out_indices`` with the index LOCAL to each loop, and so does ``_split_is_out``.

    stem: patch_embed; the patch grid and the image size go in ``aux`` (the pooling between the loops needs
    the image size). The ops between the loops (take the first sub-patch, add the interpolated position embedding,
    dropout) are part of the first main-loop step, so a cut at the meeting point carries the 5-D tensor. post: the
    first loop's output is the 5-D tensor un-grouped to (B, C, H, W); the second's is the tokens as (B, C, Hp, Wp).

    Deviation: in the forward, an output of the FIRST loop replaces the carried tensor (``x = ...; outs.append(x)``),
    which breaks the next block, so no working configuration has one; the split does not reproduce that."""

    def _split_stem(self, s):
        B, C, H, W = s.x.shape
        s.aux['hw'] = (H // self.patch_size, W // self.patch_size)
        s.aux['img_hw'] = (H, W)
        s.x = self.patch_embed(s.x)

    def _split_units(self):
        return list(self.blocks)

    def _split_is_out(self, i):
        n = _hivit_first_loop(self)
        return i in self.out_indices if i < n else (i - n) in self.out_indices

    def _split_step(self, i, blk, s):
        if i < _hivit_first_loop(self):
            s.x = blk(s.x)
            return
        if i == _hivit_first_loop(self):
            H, W = s.aux['img_hw']
            x = s.x[..., 0, 0, :]
            if self.ape:
                x = x + self.interpolate_pos_encoding(x, H, W)
            s.x = self.pos_drop(x)
        s.x = blk(s.x, True if self.rpe else None)

    def _split_post(self, i, s):
        Hp, Wp = s.aux['hw']
        x = s.x
        B = x.shape[0]
        if i < _hivit_first_loop(self):
            return x.reshape(B, Hp, Wp, *x.shape[-3:]).permute(0, 5, 1, 3, 2, 4).reshape(
                B, -1, Hp * x.shape[-3], Wp * x.shape[-2]).contiguous()
        return x.transpose(1, 2).view(B, -1, Hp, Wp).contiguous()


class MMPretrainXCiTSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``XCiT``: two loops, ``xca_layers`` then ``ca_layers``; the units are numbered across both
    (``out_indices`` count them so). stem: ``patch_embed`` (its grid in ``aux``), the Fourier position encoding, dropout.
    The class token is concatenated in front of the patches BETWEEN the loops: it is part of the first class-attention
    layer's step (a cut after the last XCA layer carries no class token). The final ``norm`` runs after the last
    class-attention layer, output or not. post: the class's own ``_format_output`` (told whether the class token is
    present, which it is from the first class-attention layer on)."""

    def _split_stem(self, s):
        B = s.x.shape[0]
        x, (Hp, Wp) = self.patch_embed(s.x)
        if self.use_pos_embed:
            pos_encoding = self.pos_embed(B, Hp, Wp)
            x = x + pos_encoding.reshape(B, -1, x.size(1)).permute(0, 2, 1)
        s.x = self.pos_drop(x)
        s.aux['hw'] = (Hp, Wp)

    def _split_units(self):
        return list(self.xca_layers) + list(self.ca_layers)

    def _split_step(self, i, layer, s):
        import torch
        n = len(self.xca_layers)
        if i < n:
            s.x = layer(s.x, *s.aux['hw'])
            return
        if i == n:
            s.x = torch.cat((self.cls_token.expand(s.x.shape[0], -1, -1), s.x), dim=1)
        s.x = layer(s.x)
        if i - n == len(self.ca_layers) - 1:
            s.x = self.norm(s.x)

    def _split_post(self, i, s):
        return self._format_output(s.x, s.aux['hw'], i >= len(self.xca_layers))


# ============================ mmseg ViT / BEiT / MAE, mmaction2 VideoMAE ViT ============================
_EMBEDDING = object()       # the stand-in unit that makes the ``out_origin`` output a cut position of its own


def _seg_vit_layer(vit, i):
    """The layer index of unit ``i`` (units are shifted by one when ``out_origin`` adds the embedding unit)."""
    return i - 1 if vit.out_origin else i


class MMSegViTSplitMixin(StageLoopSplitMixin):
    """mmseg ``VisionTransformer``. stem: patch_embed -> class token -> ``_pos_embeding`` -> (drop the class token
    when ``not with_cls_token``) -> (pre-norm); the patch grid in ``aux``. unit: a layer; the final norm runs after
    the last layer. post: the patch tokens (without the class token) as (B, C, H, W), and with ``output_cls_token``
    ``[map, cls]`` (a list).

    ``out_origin`` adds an output of the embedded tokens BEFORE the first layer, ahead of the layers' outputs. To
    let a cut fall after it, the units then start with a stand-in for the embedding, which does nothing and is
    an output stage: cut ``k`` is after ``k - 1`` of these units, so with ``out_origin`` the cut numbers are one
    higher than the layer index (cut 1 = the embedded tokens)."""

    def _split_stem(self, s):
        import torch
        B = s.x.shape[0]
        x, hw_shape = self.patch_embed(s.x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self._pos_embeding(x, hw_shape, self.pos_embed)
        if not self.with_cls_token:
            x = x[:, 1:]
        if self.pre_norm:
            x = self.pre_ln(x)
        s.x = x
        s.aux['hw'] = tuple(hw_shape)

    def _split_units(self):
        return ([_EMBEDDING] if self.out_origin else []) + list(self.layers)

    def _split_is_out(self, i):
        if self.out_origin and i == 0:
            return True
        return _seg_vit_layer(self, i) in self.out_indices

    def _split_step(self, i, layer, s):
        if layer is _EMBEDDING:
            return
        s.x = layer(s.x)
        if _seg_vit_layer(self, i) == len(self.layers) - 1 and self.final_norm:
            s.x = self.norm1(s.x)

    def _split_post(self, i, s):
        x = s.x
        out = x[:, 1:] if self.with_cls_token else x
        B, _, C = out.shape
        out = out.reshape(B, *s.aux['hw'], C).permute(0, 3, 1, 2).contiguous()
        if self.output_cls_token:
            out = [out, x[:, 0]]
        return out


class MMSegBEiTSplitMixin(StageLoopSplitMixin):
    """mmseg ``BEiT``. stem: patch_embed -> class token. unit: a layer, the final norm after the last one. post: the
    patch tokens as (B, C, H, W)."""

    def _split_stem(self, s):
        import torch
        B = s.x.shape[0]
        x, hw_shape = self.patch_embed(s.x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        s.x = torch.cat((cls_tokens, x), dim=1)
        s.aux['hw'] = tuple(hw_shape)

    def _split_units(self):
        return list(self.layers)

    def _split_step(self, i, layer, s):
        s.x = layer(s.x)
        if i == len(self.layers) - 1 and self.final_norm:
            s.x = self.norm1(s.x)

    def _split_post(self, i, s):
        out = s.x[:, 1:]
        B, _, C = out.shape
        return out.reshape(B, *s.aux['hw'], C).permute(0, 3, 1, 2).contiguous()


class MMSegMAESplitMixin(MMSegBEiTSplitMixin):
    """mmseg ``MAE``: BEiT's loop with ``x + pos_embed`` after the class token."""

    def _split_stem(self, s):
        super()._split_stem(s)
        s.x = s.x + self.pos_embed


class VideoMAEViTSplitMixin(StageLoopSplitMixin):
    """mmaction2 ``VisionTransformer`` (VideoMAE): tubelet tokens, no ``out_indices``, one output after the LAST block
    returned bare (not in a tuple). stem: patch_embed -> + position embedding (interpolated over the grid when the
    input's grid differs from ``grid_size``) -> dropout; the spatial grid in ``aux``. post: ``norm``, then one of
    three forms: a (B, C, T', H', W') map (``return_feat_map``), ``fc_norm`` of the token mean, or the first token."""

    def _split_stem(self, s):
        import torch.nn.functional as F
        x = s.x
        h, w = x.shape[-2:]
        h //= self.patch_size
        w //= self.patch_size
        x = self.patch_embed(x)[0]
        if (h, w) != self.grid_size:
            pos_embed = self.pos_embed.reshape(-1, *self.grid_size, self.embed_dims)
            pos_embed = pos_embed.permute(0, 3, 1, 2)
            pos_embed = F.interpolate(pos_embed, size=(h, w), mode='bicubic', align_corners=False)
            pos_embed = pos_embed.permute(0, 2, 3, 1).flatten(1, 2)
            pos_embed = pos_embed.reshape(1, -1, self.embed_dims)
        else:
            pos_embed = self.pos_embed
        x = x + pos_embed
        s.x = self.pos_drop(x)
        s.aux['hw'] = (h, w)

    def _split_units(self):
        return list(self.blocks)

    def _split_is_out(self, i):
        return i == len(self.blocks) - 1

    def _split_post(self, i, s):
        x = self.norm(s.x)
        if self.return_feat_map:
            h, w = s.aux['hw']
            x = x.reshape(x.shape[0], -1, h, w, self.embed_dims)
            return x.permute(0, 4, 1, 2, 3)
        if self.fc_norm is not None:
            return self.fc_norm(x.mean(1))
        return x[:, 0]

    def _split_return(self, outs):
        return outs[0]


# ============================ skeleton / keypoint loops ============================
class SkeletonGCNSplitMixin(StageLoopSplitMixin):
    """mmaction2 ``STGCN`` and ``AAGCN`` (the same forward; input (N, M, T, V, C): persons, frames, joints,
    coordinates). stem: permute, ``data_bn`` over the flattened (people x joints x coordinates), back to channels
    first. The blocks run on (N*M, C, T, V), where dim 0 is sample x person; the cut tensor is kept as (N, M, C,
    T, V) so that dim 0 is the sample, and each step views it as (N*M, ...) and back (a view, no copy). One output,
    after the last of the first ``num_stages`` blocks, returned bare."""

    def _split_stem(self, s):
        N, M, T, V, C = s.x.size()
        x = s.x.permute(0, 1, 3, 4, 2).contiguous()
        if self.data_bn_type == 'MVC':
            x = self.data_bn(x.view(N, M * V * C, T))
        else:
            x = self.data_bn(x.view(N * M, V * C, T))
        s.x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous()

    def _split_units(self):
        return [self.gcn[i] for i in range(self.num_stages)]

    def _split_step(self, i, block, s):
        N, M = s.x.shape[:2]
        x = block(s.x.view(N * M, *s.x.shape[2:]))
        s.x = x.reshape((N, M) + x.shape[1:])

    def _split_is_out(self, i):
        return i == self.num_stages - 1

    def _split_return(self, outs):
        return outs[0]


class TCNSplitMixin(StageLoopSplitMixin):
    """mmpose ``TCN`` (input (N, C, T)). stem: ``expand_conv`` -> dropout when set. Every temporal block is an
    output; the output is the block's raw output."""

    def _split_stem(self, s):
        x = self.expand_conv(s.x)
        if self.dropout is not None:
            x = self.dropout(x)
        s.x = x

    def _split_units(self):
        return [self.tcn_blocks[i] for i in range(self.num_blocks)]

    def _split_is_out(self, i):
        return True


class DSTFormerSplitMixin(StageLoopSplitMixin):
    """mmpose ``DSTFormer`` (input (B, F, K, C): frames, keypoints, coordinates). The forward folds frames into the
    batch, (B*F, K, feat); the cut tensor is kept as (B, F, K, feat) so that dim 0 is the sample and the frame
    count F is its dim 1 (no ``aux``), and each step folds it (a view). unit ``i`` = the pair ``(blocks_st[i],
    blocks_ts[i])``, both run on the SAME input and fused: with ``att_fuse`` by the softmax weights of
    ``attn_regress[i]``, otherwise averaged. One output after the last pair: ``norm``, returned bare."""

    def _split_stem(self, s):
        x = s.x
        if len(x.shape) == 3:
            x = x[None, :]
        assert len(x.shape) == 4
        B, F, K, C = x.shape
        x = x.reshape(-1, K, C)
        BF = x.shape[0]
        x = self.joints_embed(x)
        x = x + self.spat_embed
        _, K, C = x.shape
        x = x.reshape(-1, F, K, C) + self.temp_embed[:, :F, :, :]
        x = x.reshape(BF, K, C)
        x = self.pos_drop(x)
        s.x = x.reshape(B, F, K, C)

    def _split_units(self):
        return list(zip(self.blocks_st, self.blocks_ts))

    def _split_step(self, idx, pair, s):
        blk_st, blk_ts = pair
        B, F, K, C = s.x.shape
        x = s.x.reshape(B * F, K, C)
        x_st = blk_st(x, F)
        x_ts = blk_ts(x, F)
        if self.att_fuse:
            import torch
            att = self.attn_regress[idx]
            alpha = torch.cat([x_st, x_ts], dim=-1)
            alpha = att(alpha)
            alpha = alpha.softmax(dim=-1)
            x = x_st * alpha[:, :, 0:1] + x_ts * alpha[:, :, 1:2]
        else:
            x = (x_st + x_ts) * 0.5
        s.x = x.reshape(B, F, K, C)

    def _split_is_out(self, i):
        return i == len(self.blocks_st) - 1

    def _split_post(self, i, s):
        return self.norm(s.x)

    def _split_return(self, outs):
        return outs[0]


ROWS = [
    ('mmpretrain.models.backbones.swin_transformer', 'SwinTransformer', MMPretrainSwinSplitMixin),
    ('mmpretrain.models.selfsup.simmim', 'SimMIMSwinTransformer', MMPretrainSwinSplitMixin),
    ('mmpretrain.models.backbones.swin_transformer_v2', 'SwinTransformerV2', MMPretrainSwinV2SplitMixin),
    ('mmpretrain.models.backbones.davit', 'DaViT', MMPretrainDaViTSplitMixin),
    ('mmpretrain.models.backbones.mixmim', 'MixMIMTransformer', MMPretrainMixMIMSplitMixin),
    ('mmpose.models.backbones.swin', 'SwinTransformer', MMPoseSwinSplitMixin),
    ('mmaction.models.backbones.swin', 'SwinTransformer3D', VideoSwinSplitMixin),
    ('mmpretrain.models.backbones.mvit', 'MViT', MMPretrainMViTSplitMixin),
    ('mmaction.models.backbones.mvit', 'MViT', VideoMViTSplitMixin),
    ('mmpretrain.models.backbones.deit', 'DistilledVisionTransformer', MMPretrainDeiTSplitMixin),
    ('mmpretrain.models.backbones.deit3', 'DeiT3', MMPretrainDeiT3SplitMixin),
    ('mmpretrain.models.backbones.vit_eva02', 'ViTEVA02', MMPretrainEVA02SplitMixin),
    ('mmpretrain.models.backbones.beit', 'BEiTViT', MMPretrainBEiTViTSplitMixin),
    ('mmpretrain.models.backbones.t2t_vit', 'T2T_ViT', MMPretrainT2TViTSplitMixin),
    ('mmpretrain.models.backbones.vit_sam', 'ViTSAM', MMPretrainViTSAMSplitMixin),
    ('mmpretrain.models.backbones.mlp_mixer', 'MlpMixer', MMPretrainMlpMixerSplitMixin),
    ('mmpretrain.models.backbones.hivit', 'HiViT', MMPretrainHiViTSplitMixin),
    ('mmpretrain.models.backbones.xcit', 'XCiT', MMPretrainXCiTSplitMixin),
    ('mmseg.models.backbones.vit', 'VisionTransformer', MMSegViTSplitMixin),
    ('mmseg.models.backbones.beit', 'BEiT', MMSegBEiTSplitMixin),
    ('mmseg.models.backbones.mae', 'MAE', MMSegMAESplitMixin),
    ('mmaction.models.backbones.vit_mae', 'VisionTransformer', VideoMAEViTSplitMixin),
    ('mmaction.models.backbones.stgcn', 'STGCN', SkeletonGCNSplitMixin),
    ('mmaction.models.backbones.aagcn', 'AAGCN', SkeletonGCNSplitMixin),
    ('mmpose.models.backbones.tcn', 'TCN', TCNSplitMixin),
    ('mmpose.models.backbones.dstformer', 'DSTFormer', DSTFormerSplitMixin),
]
