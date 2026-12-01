"""The HRNet family: a conv stem, ``layer1``, then three more stages that each start from a branch list.

Cut units (decision D13): unit 0 is ``layer1`` (the stem convs are ``_split_stem``), then one unit per stage:
the transition from the previous branch list, then the stage. Cut 1 is after ``layer1``, where ONE tensor crosses;
cuts 2..4 are after stage 2, 3 and 4, where the cut "tensor" ``outs[-1]`` is the LIST of branch tensors.

There is no ``out_indices``: the outputs are the last stage's branch list, so only the last unit is an output
stage, and ``_split_post`` / ``_split_return`` give the container each class's own forward returns.

The stage modules (``HRModule``) write into the list they are given (``x[i] = ...``). Every transition below builds
a fresh list, exactly as the forward does, so the branch list handed over at a cut is never mutated.
"""
from .driver import StageLoopSplitMixin


class HRNetSplitMixin(StageLoopSplitMixin):
    """mmdet / mmseg / mmpose ``HRNet`` (and mmpose ``HRFormer``, which inherits mmpose HRNet's forward).

    Reproduces the forward's transition rule: stage 2 builds branch ``i`` from ``layer1``'s output (through
    ``transition1[i]`` when it is not None); stages 3 and 4 build branch ``i`` from the last branch of the previous
    stage through ``transition[i]`` when it is not None, else take the previous stage's branch ``i`` as it is.
    Returns a list (``_split_return = list``) for mmdet and mmseg; ``HRNetTupleSplitMixin`` for mmpose."""

    def _split_stem(self, s):
        x = self.conv1(s.x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        s.x = self.relu(x)

    def _split_units(self):
        return [self.layer1, self.stage2, self.stage3, self.stage4]

    def _split_step(self, i, unit, s):
        if i == 0:
            s.x = unit(s.x)
            return
        transition = getattr(self, f'transition{i}')
        x_list = []
        for j in range(getattr(self, f'stage{i + 1}_cfg')['num_branches']):
            if i == 1:                                      # stage 2: every branch from layer1's output
                x_list.append(transition[j](s.x) if transition[j] is not None else s.x)
            elif transition[j] is not None:                 # stages 3, 4: from the last branch ...
                x_list.append(transition[j](s.x[-1]))
            else:                                           # ... or the previous stage's own branch j
                x_list.append(s.x[j])
        s.x = unit(x_list)

    def _split_is_out(self, i):
        return i == len(self._split_units()) - 1

    def _split_post(self, i, s):
        return list(s.x)

    def _split_return(self, outs):
        return outs[-1]


class HRNetTupleSplitMixin(HRNetSplitMixin):
    """mmpose ``HRNet`` (and ``HRFormer``): the same forward as mmdet's, but it returns ``tuple(y_list)``."""

    def _split_return(self, outs):
        return tuple(outs[-1])


class HRNetPretrainSplitMixin(StageLoopSplitMixin):
    """mmpretrain ``HRNet``: the same stem and stages, but its transitions are applied differently. The branch list
    starts as ``[layer1 output]``; branch ``j`` of the next list is ``transition[j]`` of the previous list's
    branch ``j`` if that exists, else of the previous list's last branch (every transition is a module: ``Identity``
    where the forward of the other classes would use None). Returns ``tuple(x_list)``."""

    def _split_stem(self, s):
        x = self.conv1(s.x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        s.x = self.relu(x)

    def _split_units(self):
        return [self.layer1, self.stage2, self.stage3, self.stage4]

    def _split_step(self, i, unit, s):
        if i == 0:
            s.x = unit(s.x)
            return
        x_list = s.x if isinstance(s.x, (list, tuple)) else [s.x]   # at cut 1 one tensor crosses
        inputs = []
        for j, layer in enumerate(getattr(self, f'transition{i}')):
            if j < len(x_list):
                inputs.append(layer(x_list[j]))
            else:
                inputs.append(layer(x_list[-1]))
        s.x = unit(inputs)

    def _split_is_out(self, i):
        return i == len(self._split_units()) - 1

    def _split_post(self, i, s):
        return list(s.x)

    def _split_return(self, outs):
        return tuple(outs[-1])


class LiteHRNetSplitMixin(StageLoopSplitMixin):
    """mmpose ``LiteHRNet``. Units: ``stem`` first (so cut 1 carries one tensor, as for HRNet), then one unit per
    stage ``stage0..``, each preceded by its transition. The transition rule is the forward's: branch ``j`` is
    ``transition[j]`` of the previous list's branch ``j`` (or of its last branch when ``j`` is beyond the list)
    when the transition is set, else the previous list's branch ``j``. The optional ``IterativeHead`` and the
    ``(x[0],)`` return belong to the last unit's output (``_split_post``): the cut at the end carries the raw
    branch list, before the head."""

    def _split_units(self):
        return [self.stem] + [getattr(self, f'stage{i}') for i in range(self.num_stages)]

    def _split_step(self, i, unit, s):
        if i == 0:
            s.x = unit(s.x)
            return
        y_list = s.x if isinstance(s.x, (list, tuple)) else [s.x]
        stage_i = i - 1
        x_list = []
        transition = getattr(self, f'transition{stage_i}')
        for j in range(self.stages_spec['num_branches'][stage_i]):
            if transition[j]:
                if j >= len(y_list):
                    x_list.append(transition[j](y_list[-1]))
                else:
                    x_list.append(transition[j](y_list[j]))
            else:
                x_list.append(y_list[j])
        s.x = unit(x_list)

    def _split_is_out(self, i):
        return i == len(self._split_units()) - 1

    def _split_post(self, i, s):
        x = s.x
        if self.with_head:
            x = self.head_layer(x)
        return x[0]

    def _split_return(self, outs):
        return (outs[-1],)


ROWS = [
    ('mmdet.models.backbones.hrnet', 'HRNet', HRNetSplitMixin),
    ('mmseg.models.backbones.hrnet', 'HRNet', HRNetSplitMixin),
    ('mmpose.models.backbones.hrnet', 'HRNet', HRNetTupleSplitMixin),
    ('mmpretrain.models.backbones.hrnet', 'HRNet', HRNetPretrainSplitMixin),
    ('mmpose.models.backbones.litehrnet', 'LiteHRNet', LiteHRNetSplitMixin),
]
