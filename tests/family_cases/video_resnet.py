"""Cases for split_families/video_resnet.py: mmaction2 ResNet-pattern backbones (video inputs are (C, T, H, W)) and
mmpretrain's ResNet_CIFAR. Small widths and clips, random init."""
from . import Case, _need

_VIDEO = (3, 4, 64, 64)       # (C, T, H, W)
_SEG = 4                      # frames per clip of the TSM-style backbones: their batch is clips x frames


def _build_in_mmaction_scope(build):
    """``build()`` with mmaction as the default registry scope, for the backbones whose own code asks the registry
    for a layer by name (ResNetAudio's 'ConvAudio', a 'Conv2plus1d' conv_cfg). The scope is removed afterwards so
    the other cases in the process never see it."""
    from mmengine.registry import DefaultScope
    name = 'video_resnet_cases_mmaction'
    DefaultScope.get_instance(name, scope_name='mmaction')
    try:
        return build()
    finally:
        DefaultScope._instance_dict.pop(name, None)


def _action(name, **kw):
    def make():
        _need('mmaction')
        from mmaction.models import backbones
        return _build_in_mmaction_scope(lambda: getattr(backbones, name)(pretrained=None, **kw))
    return make


def _cifar(**kw):
    def make():
        _need('mmpretrain')
        from mmpretrain.models.backbones import ResNet_CIFAR
        return ResNet_CIFAR(depth=18, **kw)
    return make


def _kw2d(**kw):
    return dict(torchvision_pretrain=False, **kw)


_R3D = dict(pretrained2d=False)
_SLOWONLY = dict(depth=18, pretrained2d=False)
_X3D = dict(gamma_w=1.0, gamma_b=1.0, gamma_d=1.0)
_R2P1D = dict(depth=34, pretrained2d=False, conv_cfg=dict(type='Conv2plus1d'), norm_cfg=dict(type='BN3d'),
              conv1_kernel=(3, 7, 7), conv1_stride_t=1, pool1_stride_t=1, inflate=(1, 1, 1, 1),
              spatial_strides=(1, 2, 2, 2), temporal_strides=(1, 2, 2, 2), zero_init_residual=False)


def _seg(name, **kw):
    return _action(name, **_kw2d(**kw))


_CASES = [
    # 2-D per frame (batch = frames): a plain image-shaped input
    Case('mmaction.ResNet', _seg('ResNet', depth=18, out_indices=(0, 1, 2, 3)), hw=((64, 64), (75, 100))),
    Case('mmaction.ResNet[out=2,3]', _seg('ResNet', depth=18, out_indices=(2, 3)), hw=((64, 64),)),
    Case('mmaction.ResNet[out=1,bottleneck]', _seg('ResNet', depth=50, out_indices=(1,)), hw=((64, 64),)),
    Case('mmaction.ResNetTSM', _seg('ResNetTSM', depth=18, num_segments=_SEG, out_indices=(0, 1, 2, 3)),
         hw=((64, 64),), batch=_SEG, per_image=False),
    Case('mmaction.ResNetTSM[temporal_pool,out=2,3]',
         _seg('ResNetTSM', depth=18, num_segments=_SEG, temporal_pool=True, out_indices=(2, 3)),
         hw=((64, 64),), batch=_SEG, per_image=False),
    Case('mmaction.ResNetTSM[temporal_pool]',
         _seg('ResNetTSM', depth=18, num_segments=_SEG, temporal_pool=True, out_indices=(0, 1, 2, 3)),
         hw=((64, 64),), batch=_SEG, per_image=False),
    Case('mmaction.TANet', _seg('TANet', depth=50, num_segments=_SEG, out_indices=(0, 1, 2, 3)),
         hw=((64, 64),), batch=_SEG, per_image=False),
    Case('mmaction.TANet[out=2,3]', _seg('TANet', depth=50, num_segments=_SEG, out_indices=(2, 3)),
         hw=((64, 64),), batch=_SEG, per_image=False),
    # 2-D ops on N*T frames, 3-D pools by reshape: only the last stage can be an output
    Case('mmaction.C2D', _seg('C2D', depth=18, out_indices=(3,)), in_shape=_VIDEO),
    Case('mmaction.C2D[bottleneck]', _seg('C2D', depth=50, out_indices=(3,)), in_shape=(3, 6, 64, 64)),
    # 3-D video
    Case('mmaction.ResNet3d', _action('ResNet3d', depth=18, out_indices=(0, 1, 2, 3), **_R3D), in_shape=_VIDEO),
    Case('mmaction.ResNet3d[out=2,3]', _action('ResNet3d', depth=18, out_indices=(2, 3), **_R3D), in_shape=_VIDEO),
    Case('mmaction.ResNet3d[no-pool1,no-pool2,out=1,3]',
         _action('ResNet3d', depth=18, out_indices=(1, 3), with_pool1=False, with_pool2=False, **_R3D),
         in_shape=_VIDEO),
    Case('mmaction.ResNet3d[pool2,out=1]', _action('ResNet3d', depth=18, out_indices=(1,), with_pool2=True, **_R3D),
         in_shape=_VIDEO),
    Case('mmaction.ResNet3dSlowOnly', _action('ResNet3dSlowOnly', out_indices=(0, 1, 2, 3), **_SLOWONLY),
         in_shape=_VIDEO),
    Case('mmaction.ResNet3dSlowOnly[pool2,out=2,3]',
         _action('ResNet3dSlowOnly', out_indices=(2, 3), with_pool2=True, **_SLOWONLY), in_shape=_VIDEO),
    Case('mmaction.ResNet3dCSN', _action('ResNet3dCSN', depth=50, out_indices=(0, 1, 2, 3), bn_frozen=False,
                                         **_R3D), in_shape=_VIDEO),
    Case('mmaction.ResNet3dCSN[out=3]', _action('ResNet3dCSN', depth=50, out_indices=(3,), bn_frozen=False,
                                                **_R3D), in_shape=_VIDEO),
    Case('mmaction.ResNet2Plus1d', _action('ResNet2Plus1d', **_R2P1D), in_shape=(3, 8, 64, 64)),
    Case('mmaction.X3D', _action('X3D', **_X3D), in_shape=_VIDEO),
    Case('mmaction.X3D[gamma_w=0.5,3-stages]', _action('X3D', gamma_w=0.5, gamma_b=1.0, gamma_d=1.0, num_stages=3,
                                                     spatial_strides=(2, 2, 2)), in_shape=_VIDEO),
    # a (1, F, T) spectrogram
    Case('mmaction.ResNetAudio', _action('ResNetAudio', depth=50), in_shape=(1, 64, 32)),
    Case('mmaction.ResNetAudio[3-stages]', _action('ResNetAudio', depth=50, num_stages=3, strides=(1, 2, 2),
                                                   dilations=(1, 1, 1), factorize=(1, 1, 0)), in_shape=(1, 64, 32)),
    # mmpretrain
    Case('mmpretrain.ResNet_CIFAR', _cifar(out_indices=(0, 1, 2, 3)), hw=((32, 32), (31, 45))),
    Case('mmpretrain.ResNet_CIFAR[out=2,3]', _cifar(out_indices=(2, 3)), hw=((32, 32),)),
]

# The per-image test needs the unsplit forward to give the same bits for one sample alone and inside a batch of
# two. None of these does on CPU (the convs pick other kernels per batch size: max abs diff 5e-8 for X3D up to
# 4e-3 for ResNetAudio, measured), and for TSM/TANet/C2D a batch item is a frame, not a sample. So the per-image
# test is off for every case here (decision D14); the every-cut test, which compares exactly at batch 1 (or the
# clip's frame count), is unaffected.
# The per-image test tolerates the unsplit forwards' batch effects (run ledger D15); only the TSM / TANet cases,
# whose batch items are frames, opt out.
CASES = _CASES
