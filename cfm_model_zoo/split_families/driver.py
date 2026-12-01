"""The generic stage-loop split driver.

Most backbones' ``forward`` is the same shape: a stem, then a loop over stages passing one main tensor along, with
the outputs of some stages (``out_indices``) collected and returned. ``StageLoopSplitMixin.split_forward`` is that
loop, cut in two, written ONCE; a family mixin (``split_families/<group>.py``) only states what its class's
``forward`` does differently, through six hooks:

=====================  =========================  ===========================================================
hook                   default                    a family overrides it for
=====================  =========================  ===========================================================
``_split_units()``     (required)                 the modules the forward's main loop steps through, in order,
                                                  one per place a cut can go
``_split_stem(s)``     nothing                    the ops before the loop (conv stem, patch embed, cls token...)
``_split_step(i,u,s)`` ``s.x = u(s.x)``           a step that carries a shape, runs two modules, or has a fixed
                                                  op at one position (an op that runs whether or not the stage
                                                  is an output stage)
``_split_is_out(i)``   ``i in self.out_indices``  ``out_scales``, negative indices, "every stage"
``_split_post(i,s)``   ``s.x``                    what forward appends for an output stage (norm, reshape...)
``_split_return(o)``   ``tuple(o)``               the forward's own return container (a list, a bare tensor)
=====================  =========================  ===========================================================

Cut points, as for the ResNet and CSP mixins: ``cut_point = k`` cuts after unit ``k - 1`` (units numbered as the
class's own ``out_indices`` number them). The frontend runs the stem and units ``0..k-1`` and returns
``(outs, aux)``: the post-processed outputs of the output stages before the cut (none when the cut is before the
first output index), then the raw main tensor at the cut LAST (what a codec compresses), and ``aux``, the small
state that must cross the cut (a spatial shape, a frame count). The backend takes the cut tensor from ``outs[-1]``,
re-applies ``_split_post`` if unit ``k - 1`` is an output stage, and runs units ``k..``. ``outs`` is never mutated.

Mixins are stateless (methods only: no ``__init__``, no attributes, no ``__slots__``), as the other split mixins:
a backbone is re-classed in place onto ``(<Family>SplitMixin, <ExactClass>)``.

This module imports nothing from the rest of the package, so ``split_backbones`` can import it at the top.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class SplitState:
    """What the loop carries: the main tensor and the small extra state a cut must carry with it."""
    x: Any
    aux: Dict[str, Any] = field(default_factory=dict)


class StageLoopSplitMixin:
    """The one cut/resume implementation for stage-loop backbones (see the module docstring)."""

    # ---- hooks: a family overrides only what its forward does differently ----
    def _split_units(self) -> Sequence[Any]:
        raise NotImplementedError(f'{type(self).__name__} must define _split_units()')

    def _split_stem(self, s: SplitState) -> None:
        pass

    def _split_step(self, i: int, unit: Any, s: SplitState) -> None:
        s.x = unit(s.x)

    def _split_is_out(self, i: int) -> bool:
        return i in self.out_indices

    def _split_post(self, i: int, s: SplitState) -> Any:
        return s.x

    def _split_return(self, outs: List[Any]) -> Any:
        return tuple(outs)

    # ---- the generic part ----
    @property
    def num_split_stages(self) -> int:
        """The number of units a cut can follow (cut_point 1..num_split_stages)."""
        return len(self._split_units())

    def split_forward(self, x: Any, outs: Sequence[Any] = (), input_layer: int = 0,
                      output_layer: Optional[int] = None, aux: Optional[Dict[str, Any]] = None):
        """The class's own forward, cut in two.

        Frontend: ``split_forward(x, output_layer=k - 1)`` -> ``(outs, aux)``, the cut tensor last in ``outs``.
        Backend: ``split_forward(None, outs=outs, aux=aux, input_layer=k)`` -> what ``forward`` returns.
        ``input_layer=0`` without ``output_layer`` runs the whole forward."""
        units = self._split_units()
        s = SplitState(x, dict(aux or {}))
        outs = list(outs)                                   # a copy: the caller's list is never mutated
        if input_layer == 0:
            self._split_stem(s)
        else:                                               # resume after unit input_layer - 1
            s.x = outs.pop()                                # the cut tensor (a codec's output) is last
            if self._split_is_out(input_layer - 1):
                outs.append(self._split_post(input_layer - 1, s))
        for i in range(input_layer, len(units)):
            self._split_step(i, units[i], s)
            if i == output_layer:                           # the frontend stops here, before any post
                return outs + [s.x], s.aux
            if self._split_is_out(i):
                outs.append(self._split_post(i, s))
        return self._split_return(outs)


# The hook names a family mixin may define (the statelessness test allows exactly these).
HOOKS = ('_split_units', '_split_stem', '_split_step', '_split_is_out', '_split_post', '_split_return')
