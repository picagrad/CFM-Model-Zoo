"""Cases for split_families/stage_pairs.py: backbones whose unit is a downsample/stage pair, a flat token-stage list,
a stage with its own downsample, or a stage with its own patch embed. Small widths and depths, random init."""
from . import Case, _need


def _make(package, name, **kw):
    def make():
        _need(package)
        import importlib
        return getattr(importlib.import_module(f'{package}.models.backbones'), name)(**kw)
    return make


# 4 stages, 1 block each; widths 8..64
_CONVNEXT = dict(arch={'depths': [1, 1, 1, 1], 'channels': [8, 16, 32, 64]})
_HORNET = dict(arch={'base_dim': 8, 'depths': [1, 1, 1, 1], 'orders': [2, 2, 2, 2],
                     'dw_cfg': [dict(type='DW', kernel_size=7)] * 4})
_EDGENEXT = dict(arch={'channels': [8, 16, 32, 64], 'depths': [1, 1, 1, 1], 'num_heads': [1, 1, 1, 1]})
_REPMLP = dict(arch={'channels': [8, 16, 32, 64], 'depths': [1, 1, 1, 1], 'sharesets_nums': [1, 1, 1, 1]},
               img_size=64)
_METAFORMER = dict(arch={'layers': [1, 1, 1, 1], 'embed_dims': [8, 16, 32, 64], 'mlp_ratios': [2, 2, 2, 2],
                         'layer_scale_init_value': 1e-5})
_EFFFORMER = dict(arch={'layers': [1, 1, 1, 1], 'embed_dims': [8, 16, 32, 64],
                        'downsamples': [False, True, True, True], 'vit_num': 1})
_VAN = dict(arch={'embed_dims': [8, 16, 32, 64], 'depths': [1, 1, 1, 1], 'ffn_ratios': [2, 2, 2, 2]})
_TINYVIT = dict(arch={'channels': [8, 16, 32, 64], 'num_heads': [1, 1, 2, 2], 'depths': [1, 1, 1, 1]},
                img_size=(64, 64))
_TWINS = {'embed_dims': [8, 16, 32, 64], 'depths': [1, 1, 1, 1], 'num_heads': [1, 2, 2, 4],
          'patch_sizes': [4, 2, 2, 2], 'strides': [4, 2, 2, 2], 'mlp_ratios': [2, 2, 2, 2],
          'sr_ratios': [4, 2, 2, 1]}
_TWINS_SVT = dict(_TWINS, window_sizes=[7, 7, 7, 7])
# mmdet / mmpose PVT and mmseg MiT: the stage widths are embed_dims * num_heads[i]
_PVT = dict(embed_dims=8, num_layers=[1, 1, 1, 1], num_heads=[1, 2, 4, 8], mlp_ratios=[2, 2, 2, 2])
_MIT = dict(embed_dims=8, num_layers=[1, 1, 1, 1], num_heads=[1, 2, 4, 8], mlp_ratio=2)
_MSCAN = dict(embed_dims=[8, 16, 32, 64], mlp_ratios=[2, 2, 2, 2], depths=[1, 1, 1, 1],
              norm_cfg=dict(type='BN'))
# sizes the fixed-size classes need
_HW64 = ((64, 64),)
_HW_EFF = ((224, 224),)      # the attention of the last stage is built for 7 x 7 tokens; its H // 2 must be exact
_HW224 = ((224, 224),)
_HW_PVT = ((128, 128), (96, 160))      # divisible by 32 for four stages with strides 4, 2, 2, 2

CASES = [
    # ---- two parallel lists ----
    Case('mmpretrain.ConvNeXt', _make('mmpretrain', 'ConvNeXt', **_CONVNEXT), hw=_HW_PVT),
    Case('mmpretrain.ConvNeXt[out=1,2,3,nogap]',
         _make('mmpretrain', 'ConvNeXt', out_indices=(1, 2, 3), gap_before_final_norm=False, **_CONVNEXT), hw=_HW_PVT),
    Case('mmpretrain.ConvNeXt[out=2,3,gap]',
         _make('mmpretrain', 'ConvNeXt', out_indices=(2, 3), **_CONVNEXT), hw=_HW_PVT),
    Case('mmpretrain.HorNet', _make('mmpretrain', 'HorNet', **_HORNET), hw=_HW_PVT),
    Case('mmpretrain.HorNet[out=1,2,3,nogap]',
         _make('mmpretrain', 'HorNet', out_indices=(1, 2, 3), gap_before_final_norm=False, **_HORNET), hw=_HW_PVT),
    Case('mmpretrain.HorNet[with_cp,out=2,3]',
         _make('mmpretrain', 'HorNet', out_indices=(2, 3), with_cp=True, **_HORNET), hw=_HW_PVT),
    Case('mmpretrain.EdgeNeXt', _make('mmpretrain', 'EdgeNeXt', **_EDGENEXT), hw=_HW_PVT),
    Case('mmpretrain.EdgeNeXt[out=0,1,2,3,nogap,pos_embed]',
         _make('mmpretrain', 'EdgeNeXt', out_indices=(0, 1, 2, 3), gap_before_final_norm=False,
               use_pos_embd_global=True, **_EDGENEXT), hw=_HW_PVT),
    Case('mmpretrain.EdgeNeXt[out=2,3,pos_embed]',
         _make('mmpretrain', 'EdgeNeXt', out_indices=(2, 3), use_pos_embd_global=True, **_EDGENEXT), hw=_HW_PVT),
    Case('mmpretrain.RepMLPNet', _make('mmpretrain', 'RepMLPNet', **_REPMLP), hw=_HW64),
    Case('mmpretrain.RepMLPNet[out=1,2,3]', _make('mmpretrain', 'RepMLPNet', out_indices=(1, 2, 3), **_REPMLP),
         hw=_HW64),
    Case('mmpretrain.RepMLPNet[out=0,2,nofinalnorm]',
         _make('mmpretrain', 'RepMLPNet', out_indices=(0, 2, 3), final_norm=False, **_REPMLP), hw=_HW64),
    # ---- one flat list ----
    Case('mmpretrain.PoolFormer', _make('mmpretrain', 'PoolFormer', **_METAFORMER)),
    Case('mmpretrain.PoolFormer[out=2,4,6]', _make('mmpretrain', 'PoolFormer', out_indices=(2, 4, 6), **_METAFORMER)),
    Case('mmpretrain.RIFormer', _make('mmpretrain', 'RIFormer', **_METAFORMER)),
    Case('mmpretrain.RIFormer[out=2,4,6]', _make('mmpretrain', 'RIFormer', out_indices=(2, 4, 6), **_METAFORMER)),
    Case('mmpretrain.EfficientFormer', _make('mmpretrain', 'EfficientFormer', **_EFFFORMER), hw=_HW_EFF),
    Case('mmpretrain.EfficientFormer[out=1,2,3,reshape]',
         _make('mmpretrain', 'EfficientFormer', out_indices=(1, 2, 3), reshape_last_feat=True, **_EFFFORMER),
         hw=_HW_EFF),
    Case('mmpretrain.EfficientFormer[out=2,3,Flat-mid-stage]',
         _make('mmpretrain', 'EfficientFormer', out_indices=(2, 3),
               arch=dict(_EFFFORMER['arch'], layers=[1, 1, 1, 2])), hw=_HW_EFF),
    Case('mmpretrain.EfficientFormer[out=0,3,vit0,reshape]',
         _make('mmpretrain', 'EfficientFormer', out_indices=(0, 3), reshape_last_feat=True,
               arch=dict(_EFFFORMER['arch'], vit_num=0)), hw=_HW_EFF),
    # ---- stage lists with the downsample inside ----
    Case('mmpretrain.Vig', _make('mmpretrain', 'Vig', arch='tiny'), hw=_HW224),
    Case('mmpretrain.Vig[out=3,7,11]', _make('mmpretrain', 'Vig', arch='tiny', out_indices=(3, 7, 11)), hw=_HW224),
    Case('mmpretrain.PyramidVig', _make('mmpretrain', 'PyramidVig', arch='tiny'), hw=_HW224),
    Case('mmpretrain.PyramidVig[out=1,2,3]', _make('mmpretrain', 'PyramidVig', arch='tiny', out_indices=(1, 2, 3)),
         hw=_HW224),
    # ---- per-stage patch embed ----
    Case('mmdet.PyramidVisionTransformer', _make('mmdet', 'PyramidVisionTransformer', **_PVT), hw=_HW_PVT),
    Case('mmdet.PyramidVisionTransformer[out=2,3]',
         _make('mmdet', 'PyramidVisionTransformer', out_indices=(2, 3), **_PVT), hw=_HW_PVT),
    Case('mmdet.PyramidVisionTransformerV2', _make('mmdet', 'PyramidVisionTransformerV2', **_PVT), hw=_HW_PVT),
    Case('mmdet.PyramidVisionTransformerV2[out=1,3]',
         _make('mmdet', 'PyramidVisionTransformerV2', out_indices=(1, 3), **_PVT), hw=_HW_PVT),
    Case('mmpose.PyramidVisionTransformer', _make('mmpose', 'PyramidVisionTransformer', **_PVT), hw=_HW_PVT),
    Case('mmpose.PyramidVisionTransformer[out=2,3]',
         _make('mmpose', 'PyramidVisionTransformer', out_indices=(2, 3), **_PVT), hw=_HW_PVT),
    Case('mmpose.PyramidVisionTransformerV2', _make('mmpose', 'PyramidVisionTransformerV2', **_PVT), hw=_HW_PVT),
    Case('mmpose.PyramidVisionTransformerV2[out=1,3]',
         _make('mmpose', 'PyramidVisionTransformerV2', out_indices=(1, 3), **_PVT), hw=_HW_PVT),
    Case('mmseg.MixVisionTransformer', _make('mmseg', 'MixVisionTransformer', **_MIT), hw=_HW_PVT),
    Case('mmseg.MixVisionTransformer[out=2,3]',
         _make('mmseg', 'MixVisionTransformer', out_indices=(2, 3), **_MIT), hw=_HW_PVT),
    Case('mmseg.PCPVT', _make('mmseg', 'PCPVT', **_TWINS), hw=_HW_PVT),
    Case('mmseg.PCPVT[out=2,3,norm_after_stage]',
         _make('mmseg', 'PCPVT', out_indices=(2, 3), norm_after_stage=True, **_TWINS), hw=_HW_PVT),
    Case('mmseg.SVT', _make('mmseg', 'SVT', embed_dims=[8, 16, 32], num_heads=[1, 2, 4], mlp_ratios=[2, 2, 2],
                            depths=[1, 1, 1], sr_ratios=[4, 2, 1], out_indices=(0, 1, 2)), hw=_HW_PVT),
    Case('mmseg.SVT[out=1,2]', _make('mmseg', 'SVT', embed_dims=[8, 16, 32], num_heads=[1, 2, 4],
                                     mlp_ratios=[2, 2, 2], depths=[1, 1, 1], sr_ratios=[4, 2, 1],
                                     out_indices=(1, 2)), hw=_HW_PVT),
    Case('mmpretrain.PCPVT', _make('mmpretrain', 'PCPVT', arch=_TWINS), hw=_HW_PVT),
    Case('mmpretrain.PCPVT[out=1,2,3,norm_after_stage]',
         _make('mmpretrain', 'PCPVT', arch=_TWINS, out_indices=(1, 2, 3), norm_after_stage=True), hw=_HW_PVT),
    Case('mmpretrain.SVT', _make('mmpretrain', 'SVT', arch=_TWINS_SVT), hw=_HW_PVT),
    Case('mmpretrain.SVT[out=2,3,norm_after_stage]',
         _make('mmpretrain', 'SVT', arch=_TWINS_SVT, out_indices=(2, 3), norm_after_stage=True), hw=_HW_PVT),
    Case('mmseg.MSCAN', _make('mmseg', 'MSCAN', **_MSCAN), hw=_HW_PVT),
    Case('mmseg.MSCAN[3-stages]', _make('mmseg', 'MSCAN', embed_dims=[8, 16, 32], mlp_ratios=[2, 2, 2],
                                        depths=[1, 2, 1], num_stages=3, norm_cfg=dict(type='BN')), hw=_HW_PVT),
    Case('mmpretrain.VAN', _make('mmpretrain', 'VAN', **_VAN), hw=_HW_PVT),
    Case('mmpretrain.VAN[out=1,2,3]', _make('mmpretrain', 'VAN', out_indices=(1, 2, 3), **_VAN), hw=_HW_PVT),
    Case('mmpretrain.LeViT', _make('mmpretrain', 'LeViT', arch='128s', img_size=64), hw=_HW64),
    Case('mmpretrain.LeViT[out=1,2]', _make('mmpretrain', 'LeViT', arch='128s', img_size=64, out_indices=(1, 2)),
         hw=_HW64),
    Case('mmpretrain.TinyViT', _make('mmpretrain', 'TinyViT', **_TINYVIT), hw=_HW64),
    Case('mmpretrain.TinyViT[out=1,2,3,nogap]',
         _make('mmpretrain', 'TinyViT', out_indices=(1, 2, 3), gap_before_final_norm=False, **_TINYVIT), hw=_HW64),
]
