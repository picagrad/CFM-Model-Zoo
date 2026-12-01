"""Split mixins for the backbones of every package in ``naming.SPLIT_PACKAGES``, on the generic driver
(``driver.StageLoopSplitMixin``).

Each family module defines its mixins and ``ROWS``: ``(defining module, class name, mixin)`` for every backbone
class whose split has passed the bit-exact frontend + backend test (``tests/test_split_families.py``). Rows name
the class by where it is DEFINED (``mmpretrain.models.backbones.regnet``), so nothing here imports an mm library:
``split_backbones`` matches a backbone's ``__module__`` and ``__qualname__`` against them when it is split.
"""
import importlib
import pkgutil
from typing import Dict, Iterator, Tuple

from .driver import HOOKS, SplitState, StageLoopSplitMixin

# The family modules: every module in this package except the driver, in name order. A new family group is a
# new file (with its cases in tests/family_cases/<same name>.py); nothing else is edited.
FAMILY_MODULES = tuple(sorted(m.name for m in pkgutil.iter_modules(__path__) if m.name != 'driver'))


def iter_rows() -> Iterator[Tuple[str, str, type]]:
    for name in FAMILY_MODULES:
        yield from importlib.import_module(f'{__name__}.{name}').ROWS


def verified_by_name() -> Dict[str, type]:
    """``{'<defining module>.<class name>': mixin}`` for every row."""
    table = {}
    for module, cls_name, mixin in iter_rows():
        key = f'{module}.{cls_name}'
        if key in table and table[key] is not mixin:
            raise ValueError(f'{key} has two split mixins: {table[key].__name__} and {mixin.__name__}')
        table[key] = mixin
    return table


__all__ = ['HOOKS', 'SplitState', 'StageLoopSplitMixin', 'FAMILY_MODULES', 'iter_rows', 'verified_by_name']
