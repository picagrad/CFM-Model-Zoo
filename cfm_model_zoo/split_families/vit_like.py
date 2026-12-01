"""Vision-transformer token loops: a patch embed (+ class token + position embedding) stem, then one transformer
layer per unit at a constant token count. The patch grid ``hw`` crosses the cut in ``aux`` (the output reshape
needs it, and it cannot be read back from a (B, N, C) token tensor when the input is not square)."""
from .driver import StageLoopSplitMixin


class MMPretrainViTSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``VisionTransformer.forward`` (also run by subclasses that inherit it: MoCoV3ViT, ...).

    stem: patch_embed -> cls token concat -> + resize_pos_embed(pos_embed) -> drop_after_pos -> pre_norm.
    step i: layer(x); after the LAST layer, ln1 when final_norm (forward applies it to x itself, so it runs whether or
    not that layer is an output). post: the class's own ``_format_output(x, hw)``."""

    def _split_stem(self, s):
        import torch
        from mmpretrain.models.utils import resize_pos_embed
        B = s.x.shape[0]
        x, hw = self.patch_embed(s.x)
        if self.cls_token is not None:
            x = torch.cat((self.cls_token.expand(B, -1, -1), x), dim=1)
        x = x + resize_pos_embed(self.pos_embed, self.patch_resolution, hw, mode=self.interpolate_mode,
                                 num_extra_tokens=self.num_extra_tokens)
        s.x = self.pre_norm(self.drop_after_pos(x))
        s.aux['hw'] = tuple(hw)

    def _split_units(self):
        return list(self.layers)

    def _split_step(self, i, layer, s):
        s.x = layer(s.x)
        if i == len(self.layers) - 1 and self.final_norm:
            s.x = self.ln1(s.x)

    def _split_post(self, i, s):
        return self._format_output(s.x, s.aux['hw'])


ROWS = [
    ('mmpretrain.models.backbones.vision_transformer', 'VisionTransformer', MMPretrainViTSplitMixin),
]
