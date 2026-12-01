"""Cases for split_families/resnet_like.py."""
import importlib

from . import Case, _need


def _regnet(package, out_indices=(0, 1, 2, 3)):
    def make():
        _need(package)
        mod = importlib.import_module(f'{package}.models.backbones')
        return mod.RegNet(arch='regnetx_400mf', out_indices=out_indices)
    return make


CASES = [
    Case('mmdet.RegNet', _regnet('mmdet')),
    Case('mmdet.RegNet[out=2,3]', _regnet('mmdet', (2, 3))),
    Case('mmpose.RegNet', _regnet('mmpose')),
    Case('mmpretrain.RegNet', _regnet('mmpretrain')),
    Case('mmpretrain.RegNet[out=3]', _regnet('mmpretrain', (3,))),
]
