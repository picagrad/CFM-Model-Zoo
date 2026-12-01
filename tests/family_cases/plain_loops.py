"""Cases for split_families/plain_loops.py: the remaining plain stage loops of mmdet, mmpose, mmpretrain and mmdet3d.
Small widths / small archs, random init. mmdet3d's MinkResNet is not here (it needs MinkowskiEngine)."""
import importlib

from . import Case, _need

_SMALL = ((64, 64), (75, 101))         # for the heavy fixed-width classes (Darknet, CSP-Darknet...)


def _make(package, name, module=None, **kw):
    def make():
        _need(package)
        mod = importlib.import_module(module or f'{package}.models.backbones')
        return getattr(mod, name)(**kw)
    return make


def _csp_net():
    """The abstract ``CSPNet`` itself (the example of its docstring, smaller): the class whose forward the three
    subclasses inherit."""
    _need('mmpretrain')
    from functools import partial

    import torch.nn as nn
    from mmpretrain.models.backbones import CSPNet
    from mmpretrain.models.backbones.resnet import Bottleneck
    arch = dict(block_fn=Bottleneck, in_channels=[8, 16, 32], out_channels=[16, 32, 64], num_blocks=[1, 1, 1])
    stem_fn = partial(nn.Conv2d, out_channels=8, kernel_size=3)
    return CSPNet(arch=arch, stem_fn=stem_fn, out_indices=(0, 1, 2))


_CONVMIXER = dict(embed_dims=16, depth=4, patch_size=4, kernel_size=3)
_DENSENET = dict(growth_rate=4, depths=[2, 2, 2, 2], init_channels=8)
_REPVGG = dict(num_blocks=[1, 1, 2, 1], width_factor=[0.25, 0.25, 0.25, 0.5], group_layer_map=None, se_cfg=None)
_REPLK = dict(large_kernel_sizes=[13, 11, 9, 7], layers=[1, 1, 2, 1], channels=[16, 32, 64, 128], small_kernel=5,
              dw_ratio=1)
_REGNET = dict(w0=16, wa=16.0, wm=2.0, group_w=8, depth=6, bot_mul=1.0)
_HG = dict(downsample_times=2, stage_channels=(8, 8, 16), stage_blocks=(1, 1, 1), feat_channel=8)
_HG_POSE = dict(downsample_times=2, stage_channels=(256, 256, 256), stage_blocks=(1, 1, 1), feat_channel=256)   # its stem is fixed at 256 channels

CASES = [
    # mmdet Darknet (53 is its only depth; fixed widths, so a small input)
    Case('mmdet.Darknet', _make('mmdet', 'Darknet', depth=53), hw=_SMALL),
    Case('mmdet.Darknet[out=1,3]', _make('mmdet', 'Darknet', depth=53, out_indices=(1, 3)), hw=_SMALL),
    # mmdet SSDVGG (out_feature_indices index single ops of ``features``)
    Case('mmdet.SSDVGG', _make('mmdet', 'SSDVGG', depth=11), hw=_SMALL),
    Case('mmdet.SSDVGG[one-out]', _make('mmdet', 'SSDVGG', depth=11, out_feature_indices=(14,)), hw=_SMALL),
    Case('mmdet.SSDVGG[out=3,8,14,24]', _make('mmdet', 'SSDVGG', depth=11, out_feature_indices=(3, 8, 14, 24)),
         hw=_SMALL),
    # VGG (mmpretrain, mmpose)
    Case('mmpretrain.VGG', _make('mmpretrain', 'VGG', depth=11), hw=_SMALL),
    Case('mmpretrain.VGG[out=1,3,4]', _make('mmpretrain', 'VGG', depth=11, out_indices=(1, 3, 4)), hw=_SMALL),
    Case('mmpretrain.VGG[classifier]', _make('mmpretrain', 'VGG', depth=11, num_classes=5), hw=((224, 224),)),
    Case('mmpose.VGG', _make('mmpose', 'VGG', depth=11), hw=_SMALL),
    Case('mmpose.VGG[out=2,4,no-last-pool]', _make('mmpose', 'VGG', depth=11, out_indices=(2, 4),
                                                   with_last_pool=False), hw=_SMALL),
    Case('mmpose.VGG[classifier,out=0,2]', _make('mmpose', 'VGG', depth=11, num_classes=5, out_indices=(0, 2)),
         hw=((224, 224),)),
    # AlexNet (mmpretrain, mmpose); the classifier needs the 6 x 6 map of a 224 x 224 input
    Case('mmpretrain.AlexNet', _make('mmpretrain', 'AlexNet'), hw=((224, 224), (231, 301))),
    Case('mmpretrain.AlexNet[classifier]', _make('mmpretrain', 'AlexNet', num_classes=5), hw=((224, 224),)),
    Case('mmpose.AlexNet', _make('mmpose', 'AlexNet'), hw=((224, 224), (231, 301))),
    Case('mmpose.AlexNet[classifier]', _make('mmpose', 'AlexNet', num_classes=5), hw=((224, 224),)),
    # DenseNet
    Case('mmpretrain.DenseNet', _make('mmpretrain', 'DenseNet', arch=_DENSENET)),
    Case('mmpretrain.DenseNet[out=1,2,3]', _make('mmpretrain', 'DenseNet', arch=_DENSENET, out_indices=[1, 2, 3])),
    # ConvMixer
    Case('mmpretrain.ConvMixer', _make('mmpretrain', 'ConvMixer', arch=_CONVMIXER), hw=((64, 64), (75, 101))),
    Case('mmpretrain.ConvMixer[out=1,2]', _make('mmpretrain', 'ConvMixer', arch=_CONVMIXER, out_indices=[1, 2]),
         hw=((64, 64), (75, 101))),
    # CSPNet: the base class and the three that inherit its forward
    Case('mmpretrain.CSPNet', _csp_net, hw=_SMALL),
    Case('mmpretrain.CSPDarkNet', _make('mmpretrain', 'CSPDarkNet', depth=53), hw=_SMALL),
    Case('mmpretrain.CSPDarkNet[out=1,3,4]', _make('mmpretrain', 'CSPDarkNet', depth=53, out_indices=(1, 3, 4)),
         hw=_SMALL),
    Case('mmpretrain.CSPResNet', _make('mmpretrain', 'CSPResNet', depth=50), hw=_SMALL),
    Case('mmpretrain.CSPResNet[out=1,2,3]', _make('mmpretrain', 'CSPResNet', depth=50, out_indices=(1, 2, 3)),
         hw=_SMALL),
    Case('mmpretrain.CSPResNeXt', _make('mmpretrain', 'CSPResNeXt', depth=50), hw=_SMALL),
    Case('mmpretrain.CSPResNeXt[out=0,2]', _make('mmpretrain', 'CSPResNeXt', depth=50, out_indices=(0, 2)),
         hw=_SMALL),
    # MobileViT
    Case('mmpretrain.MobileViT', _make('mmpretrain', 'MobileViT', arch='xx_small'), hw=((64, 64), (75, 101))),
    Case('mmpretrain.MobileViT[out=2,3]', _make('mmpretrain', 'MobileViT', arch='xx_small', out_indices=(2, 3)),
         hw=((64, 64), (75, 101))),
    Case('mmpretrain.MobileViT[out=1,4]', _make('mmpretrain', 'MobileViT', arch='xx_small', out_indices=(1, 4)),
         hw=((64, 64), (75, 101))),
    # RepVGG (ppf is an Identity unless add_ppf)
    Case('mmpretrain.RepVGG', _make('mmpretrain', 'RepVGG', arch=_REPVGG, base_channels=16), hw=_SMALL),
    Case('mmpretrain.RepVGG[out=1,3]', _make('mmpretrain', 'RepVGG', arch=_REPVGG, base_channels=16,
                                             out_indices=(1, 3)), hw=_SMALL),
    Case('mmpretrain.RepVGG[ppf,out=2,3]', _make('mmpretrain', 'RepVGG', arch=_REPVGG, base_channels=16,
                                                 add_ppf=True, out_indices=(2, 3)), hw=_SMALL),
    # RepLKNet (a norm on every output stage; the transitions between stages)
    Case('mmpretrain.RepLKNet', _make('mmpretrain', 'RepLKNet', arch=_REPLK), hw=((64, 64), (96, 128))),
    Case('mmpretrain.RepLKNet[out=0,2,3]', _make('mmpretrain', 'RepLKNet', arch=_REPLK, out_indices=(0, 2, 3)),
         hw=((64, 64), (96, 128))),
    Case('mmpretrain.RepLKNet[out=1,3,with_cp]', _make('mmpretrain', 'RepLKNet', arch=_REPLK, out_indices=(1, 3),
                                                       with_cp=True), hw=((64, 64),)),
    # mmdet3d: DLANet (RGB image), SECOND and NoStemRegNet (BEV canvases)
    Case('mmdet3d.DLANet', _make('mmdet3d', 'DLANet', depth=34, norm_cfg=dict(type='BN')), hw=((64, 64), (96, 128))),
    Case('mmdet3d.DLANet[out=2,4,5]', _make('mmdet3d', 'DLANet', depth=34, norm_cfg=dict(type='BN'), out_indices=(2, 4, 5)),
         hw=((64, 64), (96, 128))),
    Case('mmdet3d.SECOND', _make('mmdet3d', 'SECOND', in_channels=8, out_channels=[8, 16, 32], layer_nums=[1, 2, 1]),
         in_shape=(8, 32, 32)),
    Case('mmdet3d.SECOND[uneven,two-blocks]',
         _make('mmdet3d', 'SECOND', in_channels=6, out_channels=[8, 16], layer_nums=[1, 1], layer_strides=[1, 2]),
         in_shape=(6, 25, 40)),
    Case('mmdet3d.NoStemRegNet', _make('mmdet3d', 'NoStemRegNet', arch=_REGNET, in_channels=16, stem_channels=16,
                                       base_channels=16), in_shape=(16, 32, 32)),
    Case('mmdet3d.NoStemRegNet[out=1,2]', _make('mmdet3d', 'NoStemRegNet', arch=_REGNET, in_channels=16,
                                                stem_channels=16, base_channels=16, out_indices=(1, 2)),
         in_shape=(16, 27, 40)),
    # Hourglass: one unit per stack (mmpose's needs sizes divisible by 16: the stem, then 2 downsample times); every stack's out_feat is an output
    Case('mmdet.HourglassNet', _make('mmdet', 'HourglassNet', num_stacks=3, **_HG), hw=((64, 64), (75, 101))),
    Case('mmdet.HourglassNet[stacks=1]', _make('mmdet', 'HourglassNet', num_stacks=1, **_HG),
         hw=((64, 64), (75, 101))),
    Case('mmpose.HourglassNet', _make('mmpose', 'HourglassNet', num_stacks=3, **_HG_POSE),
         hw=((64, 64), (96, 128))),
    Case('mmpose.HourglassNet[stacks=2]', _make('mmpose', 'HourglassNet', num_stacks=2, **_HG_POSE),
         hw=((64, 64), (96, 128))),
    Case('mmpose.HourglassAENet', _make('mmpose', 'HourglassAENet', num_stacks=3, downsample_times=2,
                                        stage_channels=(8, 8, 16), out_channels=6, feat_channels=8),
         hw=((64, 64), (96, 128))),
    Case('mmpose.HourglassAENet[stacks=1]', _make('mmpose', 'HourglassAENet', num_stacks=1, downsample_times=2,
                                                  stage_channels=(8, 8, 16), out_channels=6, feat_channels=8),
         hw=((64, 64), (96, 128))),
]
