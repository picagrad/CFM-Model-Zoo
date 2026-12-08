import logging
import sys
import warnings

# The library's progress messages ("Building model of type ...") go to the 'cfm_model_zoo' logger, which prints them
# on stderr at INFO. Silence them with logging.getLogger('cfm_model_zoo').setLevel(logging.WARNING). Its records still
# reach the root logger, and this handler prints only while the root logger has no handlers: once the caller sets up
# logging (logging.basicConfig, a file handler, ...), that setup decides what is shown, and nothing prints twice.
# The default level is INFO - 1, a value no caller sets, so _follow_root_level can tell it from a level the caller
# chose: while it is in place and the root logger has handlers, a record is shown only at the root's level or above
# (basicConfig(level=WARNING) hides the INFO messages). A level the caller sets on the library's loggers decides alone.
_DEFAULT_LEVEL = logging.INFO - 1


def _follow_root_level(record: logging.LogRecord) -> bool:
    """Logger filter for the library's loggers that emit records (attach it to each: a logger's filters do not
    see its children's records)."""
    root = logging.getLogger()
    if not root.handlers:
        return True
    name = record.name
    while name.startswith(__name__):
        if logging.getLogger(name).level not in (logging.NOTSET, _DEFAULT_LEVEL):
            return True
        name = name.rpartition('.')[0]
    return record.levelno >= root.getEffectiveLevel()


_logger = logging.getLogger(__name__)
if not _logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('%(message)s'))
    _handler.addFilter(lambda record: not logging.getLogger().handlers)
    _logger.addHandler(_handler)
    _logger.setLevel(_DEFAULT_LEVEL)
    del _handler
del _logger

# =============================================================================
# PATCH: apply_chunking_to_forward moved from modeling_utils → pytorch_utils
#
# transformers < 5.0: transformers.modeling_utils.apply_chunking_to_forward
# transformers >= 5.0: transformers.pytorch_utils.apply_chunking_to_forward
#
# mmdet's vlfuse_helper.py does:
#   from transformers.modeling_utils import apply_chunking_to_forward
# at import time (inside a try/except ImportError). When this fails silently,
# BertPreTrainedModel falls back to `object`, breaking BertEncoderLayer.__init__.
#
# This patch must run before any mmdet submodule is imported. Since all mmdet
# imports in this package go through split_utils or split_models (which are
# submodules of cfm_model_zoo), this __init__.py always runs first.
# =============================================================================
try:
    import transformers.modeling_utils as _tm
    if not hasattr(_tm, 'apply_chunking_to_forward'):
        import transformers.pytorch_utils as _pu
        if not hasattr(_pu, 'apply_chunking_to_forward'):
            import transformers as _tr
            raise RuntimeError(
                f"transformers.apply_chunking_to_forward not found in modeling_utils "
                f"or pytorch_utils (transformers=={_tr.__version__}). "
                f"This compat shim may need updating."
            )
        _tm.apply_chunking_to_forward = _pu.apply_chunking_to_forward
        del _pu
        if 'mmdet' in sys.modules:
            warnings.warn(
                "cfm_model_zoo: mmdet was imported before cfm_model_zoo.__init__ ran. "
                "The transformers 5.x compat patch for apply_chunking_to_forward may not "
                "have taken effect. If you see errors related to BertPreTrainedModel or "
                "BertEncoderLayer, ensure cfm_model_zoo is imported before mmdet.",
                stacklevel=2,
            )
    # mmpretrain's BLIP language model (imported by every `import mmpretrain.models`, and so by mmaction2's
    # MobileOneTSM) also imports prune_linear_layer (moved to pytorch_utils in transformers 5) and
    # find_pruneable_heads_and_indices (removed in transformers 5) from modeling_utils, inside a bare try/except
    # that turns PreTrainedModel into None and then fails at class definition. Both serve only BLIP's attention
    # head pruning, which nothing in this library calls: the first is re-exported, the second raises if called.
    if not hasattr(_tm, 'prune_linear_layer'):
        import transformers.pytorch_utils as _pu
        if hasattr(_pu, 'prune_linear_layer'):
            _tm.prune_linear_layer = _pu.prune_linear_layer
        del _pu
    if not hasattr(_tm, 'find_pruneable_heads_and_indices'):
        def find_pruneable_heads_and_indices(*args, **kwargs):
            raise NotImplementedError('find_pruneable_heads_and_indices was removed in transformers 5; '
                                      'cfm_model_zoo provides it only so mmpretrain imports (head pruning '
                                      'is not supported).')
        _tm.find_pruneable_heads_and_indices = find_pruneable_heads_and_indices
        del find_pruneable_heads_and_indices
    # mmpretrain's OFA imports GenerationMixin and PretrainedConfig from modeling_utils (transformers 5:
    # transformers.generation and transformers.configuration_utils).
    for _name, _home in (('GenerationMixin', 'transformers.generation'),
                         ('PretrainedConfig', 'transformers.configuration_utils')):
        if not hasattr(_tm, _name):
            import importlib as _il
            _mod = _il.import_module(_home)
            if hasattr(_mod, _name):
                setattr(_tm, _name, getattr(_mod, _name))
            del _il, _mod
    del _name, _home
    del _tm
except ImportError:
    pass  # transformers not installed; mmdet will handle this gracefully

# =============================================================================
# torch.load safe globals for OpenMMLab training checkpoints (PyTorch 2.6+)
#
# PyTorch 2.6 changed the default of `weights_only` in torch.load from False to True. mmengine's
# CheckpointLoader calls torch.load without specifying weights_only, so it is True, and some OpenMMLab
# checkpoints hold mmengine's HistoryBuffer and NumPy objects (the training state saved with the weights),
# which weights_only rejects.
#
# TORCH_LOAD_SAFE_GLOBALS lists what OpenMMLab's released checkpoints need beyond torch's own list. It is
# allowed ONLY when the caller asks for it (build_split_model(..., allowlist='defaults'), or 'defaults' inside
# an allowlist list; the default, None, allows nothing beyond torch's own list), and ONLY while the library
# loads a checkpoint itself (directory._build_once, with torch.serialization.safe_globals); importing
# cfm_model_zoo leaves torch's process-wide list as it was. Measured on all 47 registered checkpoints
# (torch 2.6.0, NumPy 2.4.2, mmengine 0.10.7): 39 need nothing; DeformableDETR, MaskFormer and Mask2Former
# (ADE20K) need every entry but getattr; DINO (R-50), GLIP and GroundingDINO need every entry (getattr
# rebuilds the HistoryBuffer's statistics methods).
#
# NumPy: these checkpoints were saved with NumPy 1.x, so their pickles name
# "numpy.core.multiarray._reconstruct" and "...scalar". In NumPy 2.x those functions live in numpy._core,
# and the unpickler matches by that string, so they are registered under the old name. A checkpoint saved
# again under NumPy 2.x (for example one read and re-saved whole, with its training state) names them
# "numpy._core.multiarray.*", so they are registered under that name too, under NumPy 1.x as well. Under
# NumPy 2.x, rebuilding a dtype yields an instance of a numpy.dtypes class, which must be allowed too.
# =============================================================================
TORCH_LOAD_SAFE_GLOBALS = ()
try:
    import collections as _collections
    import numpy as _np
    from mmengine.logging.history_buffer import HistoryBuffer as _HB
    from mmengine.logging.message_hub import MessageHub as _MH
except ImportError:
    pass  # mmengine or numpy not installed: nothing to register
else:
    try:
        # NumPy 2.x keeps these functions in numpy._core.multiarray, NumPy 1.x in numpy.core.multiarray. NumPy 1.26
        # has a partial numpy._core without a multiarray attribute, hence the getattr chain; numpy.core is reached
        # only on NumPy 1.x, where it is not deprecated.
        _multiarray = getattr(getattr(_np, '_core', None), 'multiarray', None) or _np.core.multiarray
        TORCH_LOAD_SAFE_GLOBALS = (
            _HB,
            _np.ndarray,
            _np.dtype,
            getattr,
            # checkpoints saved under NumPy 1.x name these functions numpy.core.multiarray.*
            (_multiarray._reconstruct, 'numpy.core.multiarray._reconstruct'),
            (_multiarray.scalar, 'numpy.core.multiarray.scalar'),
            # checkpoints saved under NumPy 2.x name them numpy._core.multiarray.*, whichever NumPy loads them
            (_multiarray._reconstruct, 'numpy._core.multiarray._reconstruct'),
            (_multiarray.scalar, 'numpy._core.multiarray.scalar'),
            # zoo sweep v2 (2026-11-28), all in torch's legacy (pre-zip) file format: bytes in mmpose's RTMPose face /
            # WFLW / LaPa and HRNet DeepFashion / 300W-LP checkpoints; typing.OrderedDict (rebuilt as the
            # collections.OrderedDict it aliases) in mmpretrain's EfficientFormer ones; mmengine's MessageHub (the
            # saved training state) in mmpretrain's CAE BEiT one
            bytes,
            (_collections.OrderedDict, 'typing.OrderedDict'),
            _MH,
        ) + tuple(c for c in (getattr(getattr(_np, 'dtypes', None), n, None)
                              # UInt8DType, Float32DType: mmpose's released td-hm_hrnet-w32 COCO checkpoint, 2026-11-27
                              for n in ('Float64DType', 'Int64DType', 'UInt8DType', 'Float32DType'))
                  if c is not None)
    except Exception as e:
        e.add_note(f"cfm_model_zoo: setting up the torch.load safe-globals list failed under NumPy {_np.__version__}. "
                   "This is a CFM-Model-Zoo bug; please report it with your numpy, torch and mmengine versions.")
        raise
    del _collections, _np, _HB, _MH, _multiarray
