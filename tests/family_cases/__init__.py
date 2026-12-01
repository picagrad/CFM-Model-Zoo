"""Test cases for the split_families mixins: one module per family group (``tests/family_cases/<group>.py``,
named like ``cfm_model_zoo/split_families/<group>.py``), each defining ``CASES``; this package gathers them.

One small random-init constructor per backbone class a ``split_families`` mixin splits.

A case: ``Case(id, make, hw=None)``. ``make`` builds the backbone (it calls ``_need(package)`` first, which skips the
case when that library is not installed). Give every class two cases where it can: its default ``out_indices`` and
one that skips the first stages (so cuts before the first output index are tested too). ``hw``: the input sizes to
test, default a square and an uneven one; set it for classes that need a fixed or even size. ``in_shape``, ``batch``
and ``per_image``: see ``Case``.
"""
import importlib.util
from typing import Callable, NamedTuple, Optional, Sequence, Tuple

import pkgutil

import pytest

DEFAULT_HW = ((224, 224), (231, 301))


class Case(NamedTuple):
    id: str
    make: Callable
    hw: Optional[Sequence[Tuple[int, int]]] = None
    channels: int = 3
    # The full input shape after the batch dim, for inputs that are not (C, H, W) images: (C, T, H, W) video,
    # (C, T, V) keypoints... When set, ``hw`` and ``channels`` are ignored.
    in_shape: Optional[Tuple[int, ...]] = None
    # The batch the forward needs (e.g. TSM-style backbones: a multiple of num_segments, clips x frames).
    batch: int = 1
    # False where a batch item is not an independent sample (a frame of a TSM clip): skips the per-image test.
    per_image: bool = True


def _need(package: str):
    if importlib.util.find_spec(package) is None:
        pytest.skip(f'{package} is not installed')




def _all_cases():
    cases = []
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        module = importlib.import_module(f'{__name__}.{info.name}')
        cases.extend(module.CASES)
    return cases


CASES = _all_cases()
