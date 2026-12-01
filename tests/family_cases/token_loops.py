"""Cases for split_families/token_loops.py: small random-init instances of every class it splits."""
import copy

from . import Case, _need

# ---- Swin-like: small 4-stage archs; window 4 so the patch grids (32, 16, 8, 4 at 128 px) divide into windows ----
_SWIN_ARCH = dict(embed_dims=16, depths=[1, 1, 2, 1], num_heads=[1, 2, 2, 4])
_SWIN_HW = ((128, 128), (135, 167))


def _pretrain_swin(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import SwinTransformer
        return SwinTransformer(arch=_SWIN_ARCH, img_size=128, window_size=4, **kw)
    return make


def _pretrain_swin_v2(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import SwinTransformerV2
        arch = dict(_SWIN_ARCH, extra_norm_every_n_blocks=0)
        return SwinTransformerV2(arch=arch, img_size=128, window_size=4, **kw)
    return make


_DAVIT_HW = ((128, 128), (128, 192))        # DaViT's own forward needs an even grid at every downsample


def _simmim_swin(**kw):
    """SimMIM's Swin: ``forward(x, mask)``, and with ``mask=None`` it runs ``SwinTransformer.forward`` -- the path the
    split reproduces. The test calls ``bb(x)``, so the instance's ``forward`` is pinned to ``mask=None``."""
    def make():
        _need('mmpretrain')
        from mmpretrain.models.selfsup.simmim import SimMIMSwinTransformer
        bb = SimMIMSwinTransformer(arch=_SWIN_ARCH, img_size=128, stage_cfgs=dict(window_size=4), **kw)
        bb.forward = lambda x: SimMIMSwinTransformer.forward(bb, x, None)
        return bb
    return make


def _davit(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import DaViT
        return DaViT(arch=_SWIN_ARCH, window_size=4, **kw)
    return make


def _mixmim(depths_override=None, **kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import MixMIMTransformer
        arch = dict(embed_dims=16, depths=depths_override or [1, 1, 2, 1], num_heads=[1, 2, 2, 4])
        return MixMIMTransformer(arch=arch, img_size=128, window_size=[4, 4, 4, 4], **kw)
    return make


def _pose_swin(**kw):
    def make():
        _need('mmpose')
        from mmpose.models.backbones import SwinTransformer
        return SwinTransformer(embed_dims=16, depths=(1, 1, 2, 1), num_heads=(1, 2, 2, 4), window_size=4,
                               pretrain_img_size=128, **kw)
    return make


def _video_swin(**kw):
    def make():
        _need('mmaction')
        from mmaction.models.backbones import SwinTransformer3D
        return SwinTransformer3D(arch=_SWIN_ARCH, window_size=(2, 4, 4), **kw)
    return make


_VIDEO = (3, 8, 64, 64)                      # C, T, H, W

# ---- MViT ----
_MVIT_ARCH = dict(embed_dims=16, num_layers=4, num_heads=1, downscale_indices=[1, 2])


def _pretrain_mvit(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import MViT
        return MViT(arch=_MVIT_ARCH, img_size=64, **kw)
    return make


def _video_mvit(**kw):
    def make():
        _need('mmaction')
        from mmaction.models.backbones import MViT
        return MViT(arch=_MVIT_ARCH, spatial_size=32, temporal_size=4, adaptive_kv_stride=(1, 4, 4), **kw)
    return make


# ---- other transformer loops (64 px images, 16 px patches: a 4 x 4 grid) ----
_VIT_ARCH = dict(embed_dims=64, num_layers=4, num_heads=2, feedforward_channels=128)
_VIT_HW = ((64, 64), (96, 128))


def _deit(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import DistilledVisionTransformer
        return DistilledVisionTransformer(arch=_VIT_ARCH, img_size=64, patch_size=16, **kw)
    return make


def _deit3(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import DeiT3
        return DeiT3(arch=_VIT_ARCH, img_size=64, patch_size=16, **kw)
    return make


def _eva02(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import ViTEVA02
        return ViTEVA02(arch=_VIT_ARCH, img_size=64, patch_size=16, **kw)
    return make


def _beit_vit(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import BEiTViT
        return BEiTViT(arch=_VIT_ARCH, img_size=64, patch_size=16, **kw)
    return make


def _t2t(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import T2T_ViT
        return T2T_ViT(img_size=64, embed_dims=48, num_layers=4, t2t_cfg=dict(token_dims=16),
                       layer_cfgs=dict(num_heads=2), **kw)
    return make


def _vit_sam(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import ViTSAM
        arch = dict(embed_dims=32, num_layers=4, num_heads=2, feedforward_channels=64, global_attn_indexes=[1, 3])
        return ViTSAM(arch=arch, img_size=64, patch_size=16, window_size=2, **kw)
    return make


def _mixer(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import MlpMixer
        arch = dict(embed_dims=32, num_layers=4, tokens_mlp_dims=16, channels_mlp_dims=64)
        return MlpMixer(arch=arch, img_size=64, patch_size=16, **copy.deepcopy(kw))   # it edits out_indices in place
    return make


def _hivit(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import HiViT
        arch = dict(embed_dims=32, depths=[1, 1, 8], num_heads=2)   # 6 blocks in the first loop; an output index must clear them
        return HiViT(arch=arch, img_size=64, patch_size=16, **copy.deepcopy(kw))     # it edits out_indices in place
    return make


def _xcit(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import XCiT
        return XCiT(img_size=64, patch_size=16, embed_dims=32, depth=3, cls_attn_layers=2, num_heads=2, **kw)
    return make


def _seg_vit(**kw):
    def make():
        _need('mmseg')
        from mmseg.models.backbones import VisionTransformer
        return VisionTransformer(img_size=64, patch_size=16, embed_dims=32, num_layers=4, num_heads=2, mlp_ratio=2,
                                 **kw)
    return make


def _seg_beit(**kw):
    def make():
        _need('mmseg')
        from mmseg.models.backbones import BEiT
        return BEiT(img_size=64, patch_size=16, embed_dims=32, num_layers=4, num_heads=2, mlp_ratio=2, **kw)
    return make


def _seg_mae(**kw):
    def make():
        _need('mmseg')
        from mmseg.models.backbones import MAE
        return MAE(img_size=64, patch_size=16, embed_dims=32, num_layers=4, num_heads=2, mlp_ratio=2, **kw)
    return make


def _videomae(**kw):
    def make():
        _need('mmaction')
        from mmaction.models.backbones import VisionTransformer
        return VisionTransformer(img_size=32, patch_size=16, embed_dims=32, depth=3, num_heads=2, num_frames=4,
                                 tubelet_size=2, **kw)
    return make


# ---- skeleton / keypoint loops ----
def _stgcn(**kw):
    def make():
        _need('mmaction')
        from mmaction.models.backbones import STGCN
        return STGCN(graph_cfg=dict(layout='coco', mode='stgcn_spatial'), base_channels=16, num_stages=4,
                     inflate_stages=[3], down_stages=[3], **kw)
    return make


def _aagcn(**kw):
    def make():
        _need('mmaction')
        from mmaction.models.backbones import AAGCN
        return AAGCN(graph_cfg=dict(layout='coco', mode='stgcn_spatial'), base_channels=16, num_stages=4,
                     inflate_stages=[3], down_stages=[3], **kw)
    return make


def _tcn(**kw):
    def make():
        _need('mmpose')
        from mmpose.models.backbones import TCN
        return TCN(in_channels=8, stem_channels=16, **kw)
    return make


def _dstformer(**kw):
    def make():
        _need('mmpose')
        from mmpose.models.backbones import DSTFormer
        return DSTFormer(in_channels=3, feat_size=32, num_heads=2, num_keypoints=17, seq_len=9, **kw)
    return make


_SKELETON = (2, 12, 17, 3)                  # M persons, T frames, V joints, C coordinates (after the batch dim)


CASES = [
    # mmpretrain SwinTransformer
    Case('mmpretrain.SwinTransformer[out=3]', _pretrain_swin(), hw=_SWIN_HW),
    Case('mmpretrain.SwinTransformer[out=1,3,abs-pos]', _pretrain_swin(out_indices=(1, 3), use_abs_pos_embed=True),
         hw=_SWIN_HW),
    Case('mmpretrain.SwinTransformer[out=0,2,after-downsample]',
         _pretrain_swin(out_indices=(0, 2), out_after_downsample=True), hw=_SWIN_HW),
    Case('mmpretrain.SwinTransformer[out=0..3,pad-small]', _pretrain_swin(out_indices=(0, 1, 2, 3), pad_small_map=True),
         hw=_SWIN_HW),
    Case('mmpretrain.SimMIMSwinTransformer[mask=None,out=1,3]', _simmim_swin(out_indices=(1, 3)), hw=_SWIN_HW),
    Case('mmpretrain.SwinTransformerV2[out=3]', _pretrain_swin_v2(), hw=_SWIN_HW),
    Case('mmpretrain.SwinTransformerV2[out=1,2]', _pretrain_swin_v2(out_indices=(1, 2)), hw=_SWIN_HW),
    Case('mmpretrain.DaViT[out=3]', _davit(), hw=_DAVIT_HW),
    # (out_after_downsample=True is not a case: DaViT's own forward fails with it, its norms are built on the
    # pre-downsample widths)
    Case('mmpretrain.DaViT[out=0,1,3]', _davit(out_indices=(0, 1, 3)), hw=_DAVIT_HW),
    Case('mmpretrain.MixMIMTransformer', _mixmim(), hw=((128, 128),)),
    Case('mmpretrain.MixMIMTransformer[deeper]', _mixmim(depths_override=[2, 1, 1, 2]), hw=((128, 128),)),
    # mmpose SwinTransformer (the stage returns the pre- and post-downsample tokens)
    Case('mmpose.SwinTransformer[out=0..3]', _pose_swin(), hw=_SWIN_HW),
    Case('mmpose.SwinTransformer[out=2,3,abs-pos]', _pose_swin(out_indices=(2, 3), use_abs_pos_embed=True),
         hw=((128, 128),)),
    # mmaction2 SwinTransformer3D
    Case('mmaction.SwinTransformer3D[out=3]', _video_swin(), in_shape=_VIDEO),
    Case('mmaction.SwinTransformer3D[out=1,3]', _video_swin(out_indices=(1, 3)), in_shape=_VIDEO),
    Case('mmaction.SwinTransformer3D[out=0,2,after-downsample]',
         _video_swin(out_indices=(0, 2), out_after_downsample=True), in_shape=_VIDEO),
    # MViT
    Case('mmpretrain.MViT[out=-1]', _pretrain_mvit(), hw=((64, 64),)),
    Case('mmpretrain.MViT[out=1,2,abs-pos]', _pretrain_mvit(out_scales=(1, 2), use_abs_pos_embed=True),
         hw=((64, 64),)),
    Case('mmaction.MViT[out=-1,cls]', _video_mvit(), in_shape=(3, 4, 32, 32)),
    Case('mmaction.MViT[out=1,2,no-cls]', _video_mvit(out_scales=(1, 2), with_cls_token=False,
                                                       output_cls_token=False), in_shape=(3, 4, 32, 32)),

    # mmpretrain DeiT / DeiT3 / EVA02 / BEiT / T2T-ViT
    Case('mmpretrain.DistilledVisionTransformer[cls_token]', _deit(), hw=_VIT_HW),
    Case('mmpretrain.DistilledVisionTransformer[featmap,out=1,3]', _deit(out_indices=(1, 3), out_type='featmap'),
         hw=_VIT_HW),
    Case('mmpretrain.DeiT3[cls_token]', _deit3(final_norm=False), hw=_VIT_HW),
    Case('mmpretrain.DeiT3[featmap,out=0,2,final-norm]', _deit3(out_indices=(0, 2, 3), out_type='featmap'),
         hw=_VIT_HW),
    Case('mmpretrain.ViTEVA02[cls_token]', _eva02(), hw=((64, 64),)),
    Case('mmpretrain.ViTEVA02[featmap,out=1,3,no-cls]',
         _eva02(out_indices=(1, 3), out_type='featmap', with_cls_token=False), hw=((64, 64),)),
    Case('mmpretrain.BEiTViT[featmap,rel-pos]', _beit_vit(out_type='featmap'), hw=((64, 64),)),
    Case('mmpretrain.BEiTViT[cls,shared-rel-pos,abs-pos,out=1,3]',
         _beit_vit(out_type='cls_token', use_rel_pos_bias=False, use_shared_rel_pos_bias=True, use_abs_pos_emb=True,
                   out_indices=(1, 3)), hw=((64, 64),)),
    Case('mmpretrain.T2T_ViT[cls_token]', _t2t(), hw=_VIT_HW),
    Case('mmpretrain.T2T_ViT[featmap,out=0,2]', _t2t(out_indices=(0, 2), out_type='featmap'), hw=_VIT_HW),
    # mmpretrain ViTSAM / MlpMixer / HiViT / XCiT
    Case('mmpretrain.ViTSAM[raw]', _vit_sam(), hw=((64, 64),)),
    Case('mmpretrain.ViTSAM[avg_featmap,out=1,3,no-reduction]',
         _vit_sam(out_indices=(1, 3), out_type='avg_featmap', out_channels=0), hw=((64, 64),)),
    Case('mmpretrain.MlpMixer[out=-1]', _mixer(), hw=((64, 64),)),
    Case('mmpretrain.MlpMixer[out=-3,-1]', _mixer(out_indices=[-3, -1]), hw=((64, 64),)),
    Case('mmpretrain.HiViT[ape]', _hivit(out_indices=[7]), hw=((64, 64), (96, 96))),
    Case('mmpretrain.HiViT[rpe,no-ape]', _hivit(out_indices=[7], rpe=True, ape=False), hw=((64, 64),)),
    Case('mmpretrain.XCiT[cls_token]', _xcit(), hw=_VIT_HW),
    Case('mmpretrain.XCiT[featmap,out=1,3,4]', _xcit(out_indices=(1, 3, 4), out_type='featmap'), hw=_VIT_HW),
    Case('mmpretrain.XCiT[avg_featmap,out=0..4,no-pos]',
         _xcit(out_indices=(0, 1, 2, 3, 4), out_type='avg_featmap', use_pos_embed=False), hw=((64, 64),)),
    # mmseg VisionTransformer / BEiT / MAE
    Case('mmseg.VisionTransformer[out=-1]', _seg_vit(), hw=_VIT_HW),
    Case('mmseg.VisionTransformer[out=1,3,cls,final-norm]',
         _seg_vit(out_indices=(1, 3), output_cls_token=True, final_norm=True), hw=_VIT_HW),
    Case('mmseg.VisionTransformer[origin,out=0,2,pre-norm]',
         _seg_vit(out_origin=True, out_indices=(0, 2), pre_norm=True), hw=_VIT_HW),
    Case('mmseg.VisionTransformer[no-cls,out=2,3]',
         _seg_vit(with_cls_token=False, out_indices=(2, 3)), hw=_VIT_HW),
    Case('mmseg.BEiT[out=-1]', _seg_beit(), hw=((64, 64),)),
    Case('mmseg.BEiT[out=1,3,final-norm]', _seg_beit(out_indices=(1, 3), final_norm=True), hw=((64, 64),)),
    Case('mmseg.MAE[out=-1]', _seg_mae(), hw=((64, 64),)),
    Case('mmseg.MAE[out=0,2,final-norm]', _seg_mae(out_indices=(0, 2), final_norm=True), hw=((64, 64),)),
    # mmaction2 VideoMAE ViT (three output forms)
    Case('mmaction.VisionTransformer[mean-pool]', _videomae(), in_shape=(3, 4, 32, 32)),
    Case('mmaction.VisionTransformer[first-token,learnable-pos]',
         _videomae(use_mean_pooling=False, use_learnable_pos_emb=True), in_shape=(3, 4, 32, 32)),
    Case('mmaction.VisionTransformer[feat-map]', _videomae(return_feat_map=True), in_shape=(3, 4, 32, 32)),
    Case('mmaction.VisionTransformer[feat-map,48px]', _videomae(return_feat_map=True), in_shape=(3, 4, 48, 48)),
    # skeleton / keypoint loops
    Case('mmaction.STGCN[VC]', _stgcn(), in_shape=_SKELETON),
    Case('mmaction.STGCN[MVC,3-stages]', _stgcn(data_bn_type='MVC'), in_shape=_SKELETON),
    Case('mmaction.AAGCN[MVC]', _aagcn(), in_shape=_SKELETON),
    Case('mmaction.AAGCN[VC]', _aagcn(data_bn_type='VC'), in_shape=_SKELETON),
    Case('mmpose.TCN[2-blocks]', _tcn(), in_shape=(8, 64)),
    Case('mmpose.TCN[3-blocks,causal,stride]', _tcn(num_blocks=3, kernel_sizes=(3, 3, 3, 3), causal=True,
                                                    use_stride_conv=True), in_shape=(8, 81)),
    Case('mmpose.DSTFormer[att-fuse]', _dstformer(depth=3), in_shape=(9, 17, 3)),
    Case('mmpose.DSTFormer[mean,5-frames]', _dstformer(depth=2, att_fuse=False), in_shape=(5, 17, 3)),
]
