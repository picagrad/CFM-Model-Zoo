"""ResNet-pattern stage loops: a conv stem, then ``self.res_layers`` (or a list like it) in order."""
from .driver import StageLoopSplitMixin


class RegNetSplitMixin(StageLoopSplitMixin):
    """RegNet (mmdet, mmpose, mmpretrain; the same forward text): ResNet's loop with a conv1/norm1/relu stem and
    no maxpool. Also mmpretrain's ``ResNet_CIFAR``, whose forward is the same."""

    def _split_stem(self, s):
        s.x = self.relu(self.norm1(self.conv1(s.x)))

    def _split_units(self):
        return [getattr(self, name) for name in self.res_layers]


ROWS = [
    ('mmdet.models.backbones.regnet', 'RegNet', RegNetSplitMixin),
    ('mmpose.models.backbones.regnet', 'RegNet', RegNetSplitMixin),
    ('mmpretrain.models.backbones.regnet', 'RegNet', RegNetSplitMixin),
]
