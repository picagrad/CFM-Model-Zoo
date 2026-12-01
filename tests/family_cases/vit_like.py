"""Cases for split_families/vit_like.py."""
from . import Case, _need

_ARCH = dict(embed_dims=64, num_layers=4, num_heads=2, feedforward_channels=128)


def _mmpretrain_vit(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import VisionTransformer
        return VisionTransformer(arch=_ARCH, img_size=224, patch_size=16, **kw)
    return make


def _mocov3_vit():
    def make():
        _need('mmpretrain')
        from mmpretrain.models.selfsup.mocov3 import MoCoV3ViT     # inherits VisionTransformer.forward
        return MoCoV3ViT(arch='mocov3-small', img_size=224, patch_size=16, out_indices=(5, 11),
                         out_type='featmap', stop_grad_conv1=True)
    return make


CASES = [
    Case('mmpretrain.VisionTransformer', _mmpretrain_vit()),                                # cls_token, last layer
    Case('mmpretrain.VisionTransformer[featmap,out=1,3]', _mmpretrain_vit(out_indices=(1, 3), out_type='featmap')),
    Case('mmpretrain.VisionTransformer[avg,prenorm,out=2,3]',
         _mmpretrain_vit(out_indices=(2, 3), out_type='avg_featmap', pre_norm=True, final_norm=True)),
    Case('mmpretrain.VisionTransformer[raw,no-final-norm,out=0,3]',
         _mmpretrain_vit(out_indices=(0, 3), out_type='raw', final_norm=False)),
    Case('mmpretrain.MoCoV3ViT[featmap,out=5,11]', _mocov3_vit(), hw=((224, 224), (240, 304))),
]
