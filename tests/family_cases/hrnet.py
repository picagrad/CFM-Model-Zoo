"""Cases for split_families/hrnet.py: tiny HRNets (1 block, 1 module per stage), both with the last stage's
multi-scale output and with its single output; mmpose HRFormer; LiteHRNet with and without its IterativeHead.
Inputs are divisible by 32 so the branch fusion lines up.

Widths: stage 2 must be at least 32/64 channels. With narrower convs, oneDNN picks a different 3x3 conv kernel
for a batch of 2 than for a batch of 1 (the class's OWN forward then differs by ~1e-7 between ``bb(x)[i]`` and
``bb(x[i:i+1])``), which the per-image test, comparing the two exactly, would blame on the split."""
import importlib

from . import Case, _need

HW = ((224, 224), (224, 320))


def _hr_extra(block='BASIC', channels=(32, 64, 128, 256), multiscale=None):
    """The ``extra`` dict of a tiny HRNet: stage1 one bottleneck branch, stages 2..4 with 2, 3, 4 branches."""
    extra = dict(stage1=dict(num_modules=1, num_branches=1, block='BOTTLENECK', num_blocks=(1,),
                             num_channels=(channels[0],)))
    for k in (2, 3, 4):
        extra[f'stage{k}'] = dict(num_modules=1, num_branches=k, block=block, num_blocks=(1,) * k,
                                  num_channels=tuple(channels[:k]))
    if multiscale is not None:
        extra['stage4']['multiscale_output'] = multiscale
    return extra


def _hrnet(package, multiscale_output=True):
    def make():
        _need(package)
        cls = importlib.import_module(f'{package}.models.backbones').HRNet
        if package == 'mmpose':     # mmpose reads multiscale_output from the stage4 dict
            return cls(_hr_extra(multiscale=multiscale_output))
        return cls(extra=_hr_extra(), multiscale_output=multiscale_output)
    return make


def _hrformer():
    _need('mmpose')
    from mmpose.models.backbones import HRFormer
    extra = dict(drop_path_rate=0.1,
                 stage1=dict(num_modules=1, num_branches=1, block='BOTTLENECK', num_blocks=(1,),
                             num_channels=(32,)))
    for k in (2, 3, 4):
        extra[f'stage{k}'] = dict(num_modules=1, num_branches=k, block='HRFORMERBLOCK', num_blocks=(1,) * k,
                                  num_channels=(32, 64, 128, 256)[:k], window_sizes=(7,) * k,
                                  num_heads=(1, 2, 4, 8)[:k], mlp_ratios=(2,) * k)
    return HRFormer(extra)


def _lite(with_head, num_stages=3):
    def make():
        _need('mmpose')
        from mmpose.models.backbones import LiteHRNet
        channels = ((8, 16), (8, 16, 32), (8, 16, 32, 64))[:num_stages]
        extra = dict(stem=dict(stem_channels=8, out_channels=8, expand_ratio=1), num_stages=num_stages,
                     stages_spec=dict(num_modules=(1, 2, 1)[:num_stages], num_branches=(2, 3, 4)[:num_stages],
                                      num_blocks=(2, 2, 2)[:num_stages],
                                      module_type=('LITE',) * num_stages, with_fuse=(True,) * num_stages,
                                      reduce_ratios=(2,) * num_stages, num_channels=channels),
                     with_head=with_head)
        return LiteHRNet(extra)
    return make


CASES = [
    Case('mmdet.HRNet', _hrnet('mmdet'), hw=HW),
    Case('mmdet.HRNet[single]', _hrnet('mmdet', False), hw=HW),
    Case('mmseg.HRNet', _hrnet('mmseg'), hw=HW),
    Case('mmseg.HRNet[single]', _hrnet('mmseg', False), hw=HW),
    Case('mmpose.HRNet', _hrnet('mmpose'), hw=HW),
    Case('mmpose.HRNet[single]', _hrnet('mmpose', False), hw=HW),
    Case('mmpretrain.HRNet', _hrnet('mmpretrain'), hw=HW),
    Case('mmpretrain.HRNet[single]', _hrnet('mmpretrain', False), hw=HW),
    # (was per_image=False; the per-image test now tolerates this, run ledger D15) HRFormer's own attention matmuls give ``bb(x)[i]`` != ``bb(x[i:i+1])`` by ~2e-7 on CPU (the
    # unsplit forward itself is not batch-size invariant at any width tried), so the per-image test's exact
    # comparison to the batch-1 forward cannot hold; the every-cut test (batch 1 both sides) is exact.
    Case('mmpose.HRFormer', _hrformer, hw=HW),
    Case('mmpose.LiteHRNet', _lite(False), hw=HW),
    Case('mmpose.LiteHRNet[head]', _lite(True), hw=HW),
    Case('mmpose.LiteHRNet[2stages]', _lite(False, 2), hw=HW),
]
