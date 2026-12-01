"""Cases for split_families/mobile.py: mobile and efficient ConvNets of mmdet, mmseg, mmpose, mmpretrain and
mmaction2. Small widths / small archs, random init."""
from . import Case, _need

_SEG = 4      # frames per clip of the TSM-style backbones: their batch is clips x frames


def _in_mmaction_scope(build):
    """``build()`` with mmaction as the default registry scope (mmaction2's MobileNetV2 asks the registry for
    ``conv_cfg=dict(type='Conv')`` by name). The scope is removed afterwards so other cases never see it."""
    from mmengine.registry import DefaultScope
    name = 'mobile_cases_mmaction'
    DefaultScope.get_instance(name, scope_name='mmaction')
    try:
        return build()
    finally:
        DefaultScope._instance_dict.pop(name, None)


def _make(package, name, **kw):
    def make():
        _need(package)
        import importlib
        return getattr(importlib.import_module(f'{package}.models.backbones'), name)(**kw)
    return make


def _action(name, **kw):
    def make():
        _need('mmaction')
        from mmaction.models import backbones
        return _in_mmaction_scope(lambda: getattr(backbones, name)(**kw))
    return make


def _action_one(name, **kw):
    def make():
        _need('mmaction')
        _need('mmpretrain')
        from mmaction.models import backbones
        return _in_mmaction_scope(lambda: getattr(backbones, name)(**kw))
    return make


_ONE = dict(pretrained2d=False)
_V3_ARCH = dict(arch='small')
# ViPNAS: depth 1 per stage keeps it quick
_VIPNAS = dict(dep=[None, 1, 1, 1, 1, 1, 1])

_CASES = [
    # MobileNetV2
    Case('mmdet.MobileNetV2', _make('mmdet', 'MobileNetV2', widen_factor=0.25)),
    Case('mmdet.MobileNetV2[out=4,7,widen=0.5]', _make('mmdet', 'MobileNetV2', widen_factor=0.5, out_indices=(4, 7))),
    Case('mmseg.MobileNetV2[one-out]', _make('mmseg', 'MobileNetV2', widen_factor=0.25, out_indices=(6,))),
    Case('mmseg.MobileNetV2[out=1,2,4,6]', _make('mmseg', 'MobileNetV2', widen_factor=0.25)),
    Case('mmseg.MobileNetV2[dilated,out=4,6]',
         _make('mmseg', 'MobileNetV2', widen_factor=0.25, strides=(1, 2, 2, 1, 1, 1, 1),
               dilations=(1, 1, 1, 1, 2, 2, 4), out_indices=(4, 6))),
    Case('mmpose.MobileNetV2', _make('mmpose', 'MobileNetV2', widen_factor=0.25)),
    Case('mmpose.MobileNetV2[out=3,5,7]', _make('mmpose', 'MobileNetV2', widen_factor=0.25, out_indices=(3, 5, 7))),
    Case('mmpretrain.MobileNetV2', _make('mmpretrain', 'MobileNetV2', widen_factor=0.25)),
    Case('mmpretrain.MobileNetV2[out=3,5,7]',
         _make('mmpretrain', 'MobileNetV2', widen_factor=0.25, out_indices=(3, 5, 7))),
    Case('mmaction.MobileNetV2', _action('MobileNetV2', widen_factor=0.25)),
    Case('mmaction.MobileNetV2[out=3,5,7]', _action('MobileNetV2', widen_factor=0.25, out_indices=(3, 5, 7))),
    Case('mmaction.MobileNetV2TSM', _action('MobileNetV2TSM', widen_factor=0.25, num_segments=_SEG,
                                            pretrained2d=False),
         hw=((64, 64),), batch=_SEG, per_image=False),
    Case('mmaction.MobileNetV2TSM[out=3,5,7]',
         _action('MobileNetV2TSM', widen_factor=0.25, num_segments=_SEG, pretrained2d=False, out_indices=(3, 5, 7)),
         hw=((64, 64),), batch=_SEG, per_image=False),
    # MobileNetV3
    Case('mmseg.MobileNetV3', _make('mmseg', 'MobileNetV3', **_V3_ARCH)),
    Case('mmseg.MobileNetV3[large,out=3,10]', _make('mmseg', 'MobileNetV3', arch='large', out_indices=(3, 10))),
    Case('mmpose.MobileNetV3', _make('mmpose', 'MobileNetV3', **_V3_ARCH)),
    Case('mmpose.MobileNetV3[out=2,5,-1]', _make('mmpose', 'MobileNetV3', arch='small', out_indices=(2, 5, -1))),
    Case('mmpose.MobileNetV3[large,out=-4,-2]', _make('mmpose', 'MobileNetV3', arch='big', out_indices=(-4, -2))),
    Case('mmpose.ViPNAS_MobileNetV3', _make('mmpose', 'ViPNAS_MobileNetV3', **_VIPNAS)),
    Case('mmpose.ViPNAS_MobileNetV3[more-depth]',
         _make('mmpose', 'ViPNAS_MobileNetV3', dep=[None, 1, 2, 1, 2, 1, 1])),
    # MobileOne
    Case('mmpretrain.MobileOne', _make('mmpretrain', 'MobileOne', arch='s0')),
    Case('mmpretrain.MobileOne[out=1,2,3]', _make('mmpretrain', 'MobileOne', arch='s0', out_indices=(1, 2, 3))),
    Case('mmpretrain.MobileOne[s1,out=0,2]', _make('mmpretrain', 'MobileOne', arch='s1', out_indices=(0, 2))),
    Case('mmaction.MobileOneTSM', _action_one('MobileOneTSM', arch='s0', num_segments=_SEG, **_ONE),
         hw=((64, 64),), batch=_SEG, per_image=False),
    Case('mmaction.MobileOneTSM[out=2]',
         _action_one('MobileOneTSM', arch='s0', num_segments=_SEG, out_indices=(2,), **_ONE),
         hw=((64, 64),), batch=_SEG, per_image=False),
    # ShuffleNet
    Case('mmpretrain.ShuffleNetV1', _make('mmpretrain', 'ShuffleNetV1', widen_factor=0.5)),
    Case('mmpretrain.ShuffleNetV1[out=0,1,2]', _make('mmpretrain', 'ShuffleNetV1', widen_factor=0.5,
                                                    out_indices=(0, 1, 2))),
    Case('mmpretrain.ShuffleNetV2', _make('mmpretrain', 'ShuffleNetV2', widen_factor=0.5)),
    Case('mmpretrain.ShuffleNetV2[out=1,2,3]', _make('mmpretrain', 'ShuffleNetV2', widen_factor=0.5,
                                                    out_indices=(1, 2, 3))),
    Case('mmpose.ShuffleNetV1', _make('mmpose', 'ShuffleNetV1', widen_factor=0.5)),
    Case('mmpose.ShuffleNetV1[out=0,1,2]', _make('mmpose', 'ShuffleNetV1', widen_factor=0.5, out_indices=(0, 1, 2))),
    Case('mmpose.ShuffleNetV2', _make('mmpose', 'ShuffleNetV2', widen_factor=0.5)),
    Case('mmpose.ShuffleNetV2[out=1,2,3]', _make('mmpose', 'ShuffleNetV2', widen_factor=0.5, out_indices=(1, 2, 3))),
    # EfficientNet
    Case('mmdet.EfficientNet', _make('mmdet', 'EfficientNet', arch='b0', out_indices=(0, 1, 2, 3, 4, 5, 6))),
    Case('mmdet.EfficientNet[out=3,5]', _make('mmdet', 'EfficientNet', arch='b0', out_indices=(3, 5))),
    Case('mmpretrain.EfficientNet', _make('mmpretrain', 'EfficientNet', arch='b0')),
    Case('mmpretrain.EfficientNet[out=2,4,6]', _make('mmpretrain', 'EfficientNet', arch='b0', out_indices=(2, 4, 6))),
    Case('mmpretrain.EfficientNetV2', _make('mmpretrain', 'EfficientNetV2', arch='s')),
    Case('mmpretrain.EfficientNetV2[out=3,5,-1]', _make('mmpretrain', 'EfficientNetV2', arch='s',
                                                       out_indices=(3, 5, -1))),
]


# The per-image test compares each batch item's resume with the UNSPLIT forward on that image alone, exactly. For
# these cases the unsplit forward itself is not batch-invariant on CPU (the convolutions pick different kernels at
# batch 2 and batch 1): the largest absolute difference between ``backbone(x)[i]`` and ``backbone(x[i:i+1])``, at
# 224x224 (measured 2026-11-26, cfm_zoo, CPU), is given here, and the per-image test is skipped for them. The
# every-cut test (batch 1 on both sides) stays exact for them.
_UNSPLIT_BATCH_EFFECT = {
    'mmdet.MobileNetV2': 2.9e-10,
    'mmdet.MobileNetV2[out=4,7,widen=0.5]': 2.5e-11,
    'mmpose.MobileNetV2': 1.4e-12,
    'mmpose.MobileNetV2[out=3,5,7]': 1.9e-9,
    'mmpretrain.MobileNetV2': 1.4e-12,
    'mmpretrain.MobileNetV2[out=3,5,7]': 1.9e-9,
    'mmaction.MobileNetV2': 1.4e-12,
    'mmaction.MobileNetV2[out=3,5,7]': 1.9e-9,
    'mmpose.MobileNetV3': 1.7e-13,
    'mmpose.MobileNetV3[out=2,5,-1]': 5.6e-9,
    'mmpose.ViPNAS_MobileNetV3': 1.1e-13,
    'mmpose.ViPNAS_MobileNetV3[more-depth]': 9.9e-14,
    'mmpretrain.EfficientNetV2': 7.7e-12,
    'mmpretrain.EfficientNetV2[out=3,5,-1]': 5.7e-6,
}
# The per-image test tolerates these batch effects (run ledger D15), so every case keeps per_image unless a batch
# item is a frame.
CASES = _CASES
