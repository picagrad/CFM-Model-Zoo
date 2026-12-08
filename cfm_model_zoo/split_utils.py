import dataclasses
import os
import warnings
import torch
from contextlib import contextmanager
from copy import deepcopy

from torch import nn
from torch.nn.modules.batchnorm import _NormBase
from torch.nn.modules.dropout import _DropoutNd
from torch.nn.modules.instancenorm import _InstanceNorm
from typing import Union, List, Optional, Tuple
from dataclasses import dataclass, field

from mmengine.config import Config
from mmengine.structures import BaseDataElement

try:
    from mmdet.structures import DetDataSample
    MMDET_AVAILABLE = True
except ImportError:
    MMDET_AVAILABLE = False

try:
    from mmseg.structures import SegDataSample
    MMSEG_AVAILABLE = True
except ImportError:
    MMSEG_AVAILABLE = False

from .naming import split_class_name
from .split_backbones import SplitConvNetMixin, SwinSplitMixin, split_backbone_in_place
from .split_families import StageLoopSplitMixin


def _slice_batch(value, i: int, group: int = 1):
    """``value``'s item ``i`` along the batch dim: tensors sliced ``[i*group:(i+1)*group]`` (``group`` rows per
    sample: an mmaction2 recognizer folds clips x segments into the batch), lists/tuples element-wise, dicts
    value-wise, everything else (None, ints, shape tuples of ints) unchanged."""
    if isinstance(value, torch.Tensor):
        return value[i * group:(i + 1) * group] if value.dim() > 0 else value
    if isinstance(value, dict):
        return {k: _slice_batch(v, i, group) for k, v in value.items()}
    if isinstance(value, (list, tuple)) and any(isinstance(v, (torch.Tensor, list, tuple, dict)) for v in value):
        return type(value)(_slice_batch(v, i, group) for v in value)
    return value


def _batch_size(value) -> int:
    """The batch rows of the first tensor found in ``value`` (depth first through lists, tuples and dicts); 0 if
    there is none."""
    if isinstance(value, torch.Tensor):
        return value.shape[0] if value.dim() > 0 else 0
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for v in value:
            n = _batch_size(v)
            if n:
                return n
    return 0


class SplitFeatures:
    """What a split model's frontend hands its backend: the features at the cut, in ``outs``. One base for every
    container, so they all iterate the same way: per IMAGE (``backend(mode='loss', individual_losses=True)``
    iterates the frontend's ``inputs``), never per level -- iterating a bare tuple of levels would yield levels,
    and zip() would silently truncate. Each item is a container of the same class holding that image's slice of
    every per-image field (``_PER_IMAGE``): tensors sliced along the batch dim (``group`` rows per image), nested
    lists / tuples (e.g. DeiT-distilled's (cls, dist) token pairs) and dicts element-wise, ints and shape tuples
    passed through. Every other field (Swin's ``hw_shape``, ``device``, ``group``) is copied unchanged.
    Subclasses are dataclasses that declare their own fields; this base declares none, so each keeps its field
    order."""
    _PER_IMAGE = ('outs', 'x')
    group = 1    # batch rows per image; SplitStageFeatures declares it as a field

    def __len__(self):
        return _batch_size(self.outs) // self.group if self.outs else 0

    def __iter__(self):
        g = self.group
        for i in range(len(self)):
            yield dataclasses.replace(self, **{f: _slice_batch(getattr(self, f), i, g) for f in self._PER_IMAGE})


@dataclass
class SplitSwinFeatures(SplitFeatures):
    """A Swin backbone split by SwinSplitMixin: the output-stage features before the cut and the cut tensor
    (``outs``), the cut tensor's spatial shape (``hw_shape``, shared by every image)."""
    outs: List[torch.Tensor]
    hw_shape: torch.Tensor
    device: torch.device
    x: Optional[torch.tensor] = None


@dataclass
class SplitResNetFeatures(SplitFeatures):
    """A backbone split by a SplitConvNetMixin (ResNet, CSP): the output-stage features before the cut, then the
    cut tensor."""
    outs: List[torch.Tensor]
    device: torch.device
    x: Optional[torch.tensor] = None


# The neck cut: a cut_point past every backbone stage. The frontend runs the whole backbone AND the neck;
# the backend resumes at the head. An int, so every existing `cut_point > 0` comparison keeps working.
NECK_CUT = 100


@dataclass
class SplitNeckFeatures(SplitFeatures):
    """The neck's outputs (one entry per level, finest first) at the neck cut; an entry may itself be a tuple
    (DeiT-distilled's backbone returns (cls_token, dist_token) pairs)."""
    outs: List[torch.Tensor]
    device: torch.device
    x: Optional[torch.tensor] = None


@dataclass
class SplitStageFeatures(SplitFeatures):
    """The frontend's output for a backbone split by a ``split_families`` mixin (the generic stage-loop driver):
    ``outs`` = the output-stage features before the cut, then the cut tensor LAST (what a codec compresses);
    ``aux`` = the small state the backend needs to resume (a spatial shape, a frame count), as the backbone's
    ``split_forward`` returned it, sliced per image like ``outs``. ``group``: the batch rows per sample (an
    mmaction2 recognizer's frontend folds its clips / segments into the batch: ``group`` = that count, and one
    item is that many rows)."""
    _PER_IMAGE = ('outs', 'x', 'aux')
    outs: List[torch.Tensor]
    device: torch.device
    aux: dict = field(default_factory=dict)
    x: Optional[torch.tensor] = None
    group: int = 1


@dataclass
class SplitBackboneFeatures(SplitFeatures):
    """The last cut (cut_point = backbone.num_split_stages): the backbone's own, complete output, what its forward()
    returns, every output post-processed as the class does it (per-output norms, token reshapes, pooling). The
    backend then runs no backbone at all. ``outs``: that output as a list, ``outs[-1]`` the last output (what a codec
    compresses); ``form``: how forward() returned it ('tuple', 'list', or 'tensor' for a bare tensor), which
    ``backbone_output()`` restores. ``group``: as in SplitStageFeatures (a recognizer's clips per sample)."""
    outs: List[torch.Tensor]
    device: torch.device
    x: Optional[torch.tensor] = None
    group: int = 1
    form: str = 'tuple'

    @classmethod
    def of(cls, output, device, group: int = 1) -> 'SplitBackboneFeatures':
        """Wrap what a backbone's forward() returned."""
        if isinstance(output, torch.Tensor):
            return cls(outs=[output], device=device, group=group, form='tensor')
        if isinstance(output, (list, tuple)):
            return cls(outs=list(output), device=device, group=group,
                       form='list' if isinstance(output, list) else 'tuple')
        raise TypeError(f'a backbone returned {type(output).__name__}; expected a tensor, a tuple or a list')

    def backbone_output(self):
        """The backbone's output as its forward() returned it (with any codec output put into ``outs``)."""
        if self.form == 'tensor':
            return self.outs[0]
        return list(self.outs) if self.form == 'list' else tuple(self.outs)


def _is_last_cut(model) -> bool:
    """cut_point = the backbone's number of stages: the frontend runs the whole backbone (SplitBackboneFeatures)."""
    return 0 < model.cut_point == model.backbone.num_split_stages


def _is_recognizer(model) -> bool:
    """An mmaction2 recognizer (matched by class name, so mmaction2 need not be importable here)."""
    return any(c.__name__ == 'BaseRecognizer' for c in type(model).__mro__)


def _backbone_input(model, x):
    """What the model feeds its backbone, and the rows per sample: a recognizer folds (N, clips, ...) into
    (N * clips, ...) inside its extract_feat; everything else feeds the preprocessed batch as it is."""
    if _is_recognizer(model):
        return x.reshape((-1,) + tuple(x.shape[2:])), x.shape[1]
    return x, 1


def _feature_frontend(model: nn.Module, data : Union[torch.Tensor, dict], preprocessed: bool = False) ->dict:
    '''
    Return the split features extracted by the frontend of the split model
    if input 'data' is a dictionary, assume preprocessing has not been performed and preprocess it ourselves
    Otherwise assume that 'data' is the tensor part of the preprocessed input
    

    Args:
        model (nn.Module): The model with a backbone from which to extract features
        data (Union[torch.Tensor, dict]): Image tensor with shape (N, C, H ,W) or dictionary with 'inputs' key containing the image tensor and 
                                        'data_samples' key containing the data samples (see mmdet.structures.DetDataSample)

    Returns:
        out (dict): Dictionary with 'inputs' key that contains the split features extracted by the frontend
                    if 'data_samples' key is present in the input dictionary, it is also returned in the output dictionary


    '''
    # print(model)
    if isinstance(data, dict):
        if not preprocessed:
            data = model.frontend_preprocessor(data, model.training)
        x = data['inputs']
        out = {'inputs': x, 'data_samples': data['data_samples']} if 'data_samples' in data else {'inputs': x}
    else:
        x = data
        out = {'inputs': x}

    if model.cut_point == NECK_CUT:
        feats = model.backbone(x)    # the split backbone's own (stock) forward: every stage
        if model.with_neck:
            feats = model.neck(feats)
        out['inputs'] = SplitNeckFeatures(outs=list(feats), device=x.device)
    elif _is_last_cut(model):
        # Nothing of the backbone is left to run after this cut, so the frontend hands over the backbone's own
        # output, post-processing included (its last output normed as forward() norms it, not the raw tensor).
        x_in, group = _backbone_input(model, x)
        out['inputs'] = SplitBackboneFeatures.of(model.backbone(x_in), x.device, group)
    elif model.cut_point > 0 and isinstance(model.backbone, StageLoopSplitMixin):
        x_in, group = _backbone_input(model, x)
        outs, aux = model.backbone.split_forward(x_in, output_layer=model.cut_point - 1)
        out['inputs'] = SplitStageFeatures(outs=outs, aux=aux, device=x.device, group=group)
    elif model.cut_point>0:
        feats =  model.backbone.split_forward(x, output_layer = model.cut_point-1)
        # data['inputs'] = {"hw_shape": out[0],
        #                   "outs": out[1]}
        if isinstance(model.backbone, SwinSplitMixin):
            out['inputs'] = SplitSwinFeatures(outs=feats[1], hw_shape=feats[0], device=x.device)
        elif isinstance(model.backbone, SplitConvNetMixin):
            out['inputs'] = SplitResNetFeatures(outs=list(feats), device=x.device)
        else:   # never hand the image on as if it were the cut features
            raise TypeError(f'Got {type(model.backbone)} backbone, but only backbones split by '
                            f'SwinSplitMixin / a SplitConvNetMixin are supported')

    return out

def _extract_feat_from_split(model: nn.Module, batch_inputs: Union[torch.Tensor, SplitSwinFeatures, SplitResNetFeatures], use_neck:bool = True) -> Tuple[torch.Tensor]:
    """Resume the backbone at model.cut_point from the frontend's split features and return its full
    multi-level features (through the neck when ``use_neck`` and the model has one).

    Args:
        model (nn.Module): The split model whose backbone resumes at its cut point
        batch_inputs: SplitSwinFeatures / SplitResNetFeatures from feature_frontend, or the
            preprocessed image tensor (N, C, H, W) at cut_point=0.

    Returns:
        tuple[Tensor]: Multi-level features that may have
        different resolutions.
    """
    # x, hw_shape, outputs = self.backbone.split_forward(batch_inputs, outs=[], output_layer=1)
    # print("splitting at layer 1")
    # print(batch_inputs)
    # print(type(batch_inputs))
    if model.cut_point == NECK_CUT:
        # The frontend already ran the backbone and the neck: hand the levels to the head as they are
        # (use_neck is moot -- there are no pre-neck features left to return).
        return tuple(batch_inputs.outs) if isinstance(batch_inputs, SplitNeckFeatures) else tuple(batch_inputs)
    if _is_last_cut(model):
        # The frontend ran the whole backbone: no stage of it is left to resume.
        if not isinstance(batch_inputs, SplitBackboneFeatures):
            raise TypeError(f'at cut_point {model.cut_point} (the last backbone stage) the backend needs the '
                            f'SplitBackboneFeatures its frontend returned (the backbone\'s whole output), got '
                            f'{type(batch_inputs).__name__}')
        x = batch_inputs.backbone_output()
        return model.neck(x) if model.with_neck and use_neck else x
    if isinstance(model.backbone, StageLoopSplitMixin):
        if isinstance(batch_inputs, SplitStageFeatures):
            x = model.backbone.split_forward(None, outs=batch_inputs.outs, aux=batch_inputs.aux,
                                             input_layer=model.cut_point)
        elif model.cut_point == 0 and isinstance(batch_inputs, torch.Tensor):   # the preprocessed batch itself
            x = model.backbone.split_forward(batch_inputs)
        else:   # never run the whole forward on cut features handed over in another container (or bare)
            raise TypeError(f'{type(model.backbone).__name__} is split by the stage-loop driver: at cut_point '
                            f'{model.cut_point} its backend needs the SplitStageFeatures its frontend returned '
                            f'(with the cut tensor replaced in outs[-1], aux and group kept), got '
                            f'{type(batch_inputs).__name__}')
        return model.neck(x) if model.with_neck and use_neck else x
    if isinstance(batch_inputs, SplitSwinFeatures):
        hw_shape = batch_inputs.hw_shape
        outs = batch_inputs.outs
        x = batch_inputs.x
    elif isinstance(batch_inputs, SplitResNetFeatures):
        outs = batch_inputs.outs
        x = batch_inputs.x
    # elif isinstance(batch_inputs, dict):
    #     x = batch_inputs["x"] if "x" in batch_inputs else None
    #     hw_shape = batch_inputs["hw_shape"]
    #     outs = batch_inputs["outs"]
    else:
        x = batch_inputs
        hw_shape = 0
        outs = []
    if isinstance(model.backbone, SwinSplitMixin):
        x = model.backbone.split_forward(x, hw_shape, outs=outs, input_layer=model.cut_point)
    elif isinstance(model.backbone, SplitConvNetMixin):
        x = model.backbone.split_forward(x, outs=outs, input_layer=model.cut_point)
    else:
        raise TypeError(f'Got {type(model.backbone)} backbone, but only backbones split by '
                        f'SwinSplitMixin / a SplitConvNetMixin are supported')
    
    if model.with_neck and use_neck:
        x = model.neck(x)
    return x


# Model families whose raw (mmengine mode='tensor') output is broken in stock mmdet/mmseg: the unsplit model
# raises the same error. Matched by class name along the MRO, so no model library has to be imported here.
_RAW_BROKEN_DETECTORS = {
    'GroundingDINO': "its forward_transformer needs the text features that its loss/predict build first",
    'GLIP': "its head needs the language features that its loss/predict build first",
}
_RAW_BROKEN_HEADS = ('MaskFormerHead', 'Mask2FormerHead')


def _raw_unsupported_reason(model: nn.Module) -> Optional[str]:
    """Why backend(mode='raw') cannot work for ``model`` (None when it can)."""
    for cls in type(model).__mro__:
        if cls.__name__ in _RAW_BROKEN_DETECTORS:
            return _RAW_BROKEN_DETECTORS[cls.__name__]
    head = getattr(model, 'decode_head', None)
    if head is not None and any(c.__name__ in _RAW_BROKEN_HEADS for c in type(head).__mro__):
        return "the MaskFormer/Mask2Former decode head needs the data samples"
    return None


def _recognizer_extract_feat(model, inputs, stage='neck', data_samples=None, test_mode=False):
    """mmaction2's ``Recognizer2D.extract_feat`` / ``Recognizer3D.extract_feat`` (v1.2.0), with the backbone resumed
    at the cut: the frontend already folded (N, clips, ...) into the batch (``SplitStageFeatures.group`` = clips);
    at cut 0 the preprocessed (N, clips, ...) tensor is folded here, as the recognizer does. Everything after the
    backbone is the recognizer's own code. Not reproduced: test_cfg.max_testing_views (chunked testing: raises),
    torchvision / timm backbones (none is split)."""
    kinds = {c.__name__ for c in type(model).__mro__}
    if not kinds & {'Recognizer2D', 'Recognizer3D'}:
        raise NotImplementedError(f'{type(model).__name__}: only Recognizer2D / Recognizer3D are split')
    test_cfg = model.test_cfg
    if test_mode and test_cfg is not None and test_cfg.get('max_testing_views', False):
        raise NotImplementedError('test_cfg.max_testing_views (chunked testing) is not supported in a split '
                                  'recognizer: unset it')
    if isinstance(inputs, SplitFeatures):
        num_segs = inputs.group
        x = _extract_feat_from_split(model, inputs, use_neck=False)
    else:
        num_segs = inputs.shape[1]
        x = _extract_feat_from_split(model, inputs.reshape((-1,) + tuple(inputs.shape[2:])), use_neck=False)
    kwargs = dict()
    if 'Recognizer3D' in kinds:
        if test_mode:
            if test_cfg is not None:
                kwargs['fcn_test'] = test_cfg.get('fcn_test', False)
            if model.with_neck:
                x, _ = model.neck(x)
            return x, kwargs
        if stage == 'backbone':
            return x, kwargs
        loss_aux = dict()
        if model.with_neck:
            x, loss_aux = model.neck(x, data_samples=data_samples)
        kwargs['loss_aux'] = loss_aux
        if stage == 'neck':
            return x, kwargs
        if model.with_cls_head and stage == 'head':
            return model.cls_head(x, **kwargs), kwargs
        return None
    # Recognizer2D
    if getattr(model, 'backbone_from', 'mmaction2') in ('torchvision', 'timm'):
        raise NotImplementedError('a torchvision / timm backbone is not split')
    if getattr(model, 'backbone_from', 'mmaction2') in ('mmcls', 'mmpretrain') and isinstance(x, tuple):
        assert len(x) == 1
        x = x[0]
    kwargs['num_segs'] = num_segs
    fcn_test = False
    if test_mode:
        if test_cfg is not None and test_cfg.get('fcn_test', False):
            fcn_test = True
            num_segs = test_cfg.get('num_segs', model.backbone.num_segments)
        kwargs['fcn_test'] = fcn_test
    if stage == 'backbone':
        return x, kwargs
    loss_aux = dict()
    if model.with_neck:
        x = [each.reshape((-1, num_segs) + each.shape[1:]).transpose(1, 2).contiguous() for each in x]
        x, loss_aux = model.neck(x, data_samples=data_samples)
        if not fcn_test:
            x = x.squeeze(2)
            kwargs['num_segs'] = 1
    elif fcn_test:
        x = x.reshape((-1, num_segs) + x.shape[1:]).transpose(1, 2).contiguous()
    kwargs['loss_aux'] = loss_aux
    if stage == 'neck':
        return x, kwargs
    if model.with_cls_head and stage == 'head':
        return model.cls_head(x, **kwargs), kwargs
    return None


def _make_split_train(new_cls):
    """Build the train() override for a split model class.

    Same shape as mmdet's ResNet.train(): call up, then put the norms back in eval when the
    flag says to. Reading ``self.freeze_norms`` at CALL time -- rather than baking it in at
    construction -- is what makes the policy fully reversible: flip it, call .train(), and
    stock behaviour is back. Freezing only writes .training flags; it never touches weights
    or running statistics, so nothing is destroyed either way.
    """
    def train(self, mode: bool = True):
        super(new_cls, self).train(mode)     # incl. mmdet's own ResNet.train()/norm_eval
        if getattr(self, 'freeze_norms', False):
            freeze_norm_layers(self)
        if getattr(self, 'freeze_stochastic', False):
            freeze_stochastic_layers(self)
        return self
    return train


_TASK_PACKAGE = {'detection': 'mmdet', 'segmentation': 'mmseg', 'classification': 'mmpretrain', 'pose': 'mmpose',
                 'action': 'mmaction', '3d': 'mmdet3d'}


def NetworkSplitter(task: str = 'detection', freeze_norms_default: bool = False,
                    package: Optional[str] = None):
    """Turn an mm model class into its Split class (a generated subclass ``<Pkg>Split<Class>``, e.g.
    ``MMDetSplitMaskRCNN``, or the decorated class itself when its name already contains 'Split').

    A Split model's __init__ makes it complete: base __init__ -> backbone re-classed in place onto
    its split class (TypeError if unsupported) -> cut_point (a validated property, also settable
    later) -> frontend preprocessor. ``package`` is the mm library whose scope builds it; ``task`` keeps the old
    call form NetworkSplitter(task='segmentation') working.
    """
    package = package or _TASK_PACKAGE[task]

    def decorator(cls):
        new_cls = (type(split_class_name(cls.__name__, package), (cls,), {}) if 'Split' not in cls.__name__
                   else cls)
        original_init = cls.__bases__[0].__init__ if cls.__name__ == new_cls.__name__ else cls.__init__

        def __init__(self, cut_point: int = 1, **kwargs):
            kwargs.pop('type', None)
            original_init(self, **kwargs)
            backbone = getattr(self, 'backbone', None)
            if backbone is None:
                raise TypeError(f'{type(self).__name__} has no backbone to split')
            split_backbone_in_place(backbone)
            self.cut_point = cut_point      # checked by the property below
            self.prepare_preprocessing()
            # mmpose's test-time flip (test_cfg.flip_test) runs the model again on inputs.flip(-1); past a cut the
            # inputs are features, and flipped features are not the features of the flipped image. A split pose
            # model therefore predicts without it (run ledger D17); set test_cfg['flip_test'] back only at cut 0.
            test_cfg = getattr(self, 'test_cfg', None)
            if isinstance(test_cfg, dict) and test_cfg.get('flip_test', False):
                test_cfg['flip_test'] = False
                warnings.warn(f'{type(self).__name__}: test_cfg.flip_test is turned off in the split model: past a cut '
                              'the backend gets features, and flipping them is not the same as the features of the '
                              'flipped image.', UserWarning, stacklevel=2)

        def _get_cut_point(self):
            state = self.__dict__
            if '_cut_point' in state:
                return state['_cut_point']
            if 'cut_point' in state:        # a model pickled before cut_point became a property
                return state['cut_point']
            raise AttributeError(f'{type(self).__name__} has no cut_point yet')

        def _set_cut_point(self, cut_point):
            n_stages = self.backbone.num_split_stages
            if (isinstance(cut_point, bool) or not isinstance(cut_point, int)
                    or not (0 <= cut_point <= n_stages or cut_point == NECK_CUT)):
                raise ValueError(f'cut_point must be an int in 0..{n_stages} for {type(self).__name__} '
                                 f'(0 splits after preprocessing, k after backbone stage k of {n_stages}; or '
                                 f'NECK_CUT = {NECK_CUT}, after the neck), got {cut_point!r}')
            if cut_point == NECK_CUT and not getattr(self, 'with_neck', False):
                # Without a neck the neck cut would hand the head the backbone's own output, which is exactly what
                # the last backbone cut hands it (that cut runs the whole backbone): one cut, two names.
                raise ValueError(f'{type(self).__name__} has no neck: its neck cut would hand the head exactly what '
                                 f'cut_point={n_stages} (the last backbone stage, the backbone\'s whole output) '
                                 f'does. Use cut_point={n_stages}.')
            if cut_point == NECK_CUT and _is_recognizer(self):
                # A recognizer folds its clips into the batch and runs its neck inside extract_feat with the data
                # samples (TPN's auxiliary loss); the neck cut runs neither, so it would feed the backbone the
                # unfolded (N, clips, ...) batch. Refuse it rather than fail inside a convolution.
                raise ValueError(f'NECK_CUT is not supported for an mmaction2 recognizer ({type(self).__name__}): '
                                 f'its neck runs inside extract_feat with the data samples. Cut at {n_stages} '
                                 f'(after the last backbone stage) instead.')
            self.__dict__['_cut_point'] = cut_point

        cut_point = property(_get_cut_point, _set_cut_point, doc=(
            'Where the model is split: 0 after preprocessing, k after backbone stage k (at k = '
            'backbone.num_split_stages the frontend hands over the backbone\'s whole output, post-processing '
            'included), NECK_CUT (100) after the neck (only for a model with a neck). Setting it moves the split at run time (feature_frontend and backend read it on every call); a '
            'value outside 0..backbone.num_split_stages that is not NECK_CUT, or not an int, raises ValueError '
            'and leaves it unchanged.'))

        @classmethod
        def create_from_cfg_and_checkpoint(cls_, cfg, checkpoint_path, device='cpu', cut_point=1, *,
                                           trust_checkpoint=False, allowlist=None):
            """Build from an explicit config (path or Config) and checkpoint, through _build_once.
            trust_checkpoint, allowlist: as in build_split_model."""
            from .directory import _build_once   # runtime import: directory imports this module
            if isinstance(cfg, (str, os.PathLike)):
                cfg = Config.fromfile(cfg)
            model = _build_once(cfg, checkpoint_path, cut_point, device, cls_._cfm_package,
                                trust_checkpoint=trust_checkpoint, allowlist=allowlist)
            if not isinstance(model, cls_):
                raise TypeError(f'{cls_.__name__}.create_from_cfg_and_checkpoint: the config builds '
                                f'{type(model).__name__}, not {cls_.__name__}')
            return model

        @classmethod
        def prepare_checkpoint(cls_, checkpoint_path, cache_dir=None):
            """Hook _build_once runs before loading. Identity unless a Split class overrides it;
            ``cache_dir`` is where an override may write a converted copy."""
            return checkpoint_path

        def prepare_preprocessing(self):
            self.frontend_preprocessor = deepcopy(self.data_preprocessor)
            self.data_preprocessor = PassThroughPreprocessor()

        def extract_feat(self, batch_inputs, stage='neck', **kwargs):
            """Extract features (the backbone resumes at cut_point). ``stage`` follows mmpretrain's ImageClassifier
            ('backbone', 'neck', 'pre_logits'); the detectors and segmentors call it without, and get 'neck'.
            An mmaction2 recognizer keeps its own contract (``data_samples``, ``test_mode``; returns
            ``(feats, loss_predict_kwargs)``): ``_recognizer_extract_feat``."""
            if _is_recognizer(self):
                return _recognizer_extract_feat(self, batch_inputs, stage=stage, **kwargs)
            if kwargs:
                raise TypeError(f'extract_feat() got unexpected keyword arguments {sorted(kwargs)}')
            if stage == 'backbone':
                return _extract_feat_from_split(self, batch_inputs, use_neck=False)
            x = _extract_feat_from_split(self, batch_inputs)
            if stage == 'neck':
                return x
            if stage == 'pre_logits':
                return self.head.pre_logits(x)
            raise ValueError(f'extract_feat: stage must be "backbone", "neck" or "pre_logits", got {stage!r}')

        def feature_frontend(self, data, preprocessed: bool = False):
            return _feature_frontend(self, data, preprocessed=preprocessed)

        def feature_backbone(self, data, use_neck: bool = False):
            '''Takes the output of feature_frontend and extracts the full set of backbone features.'''
            return _extract_feat_from_split(self, data['inputs'], use_neck=use_neck)

        # The public surface is backend(data, *, mode, **kwargs); the three modes live in the private
        # _backend_* methods below (a Split class may override them). Replaces the former public
        # backend_inference / backend_raw / backend_loss.
        def backend(self, data, *, mode=None, **kwargs):
            """Run the model from the cut onwards on ``feature_frontend``'s output.

            ``mode`` (required keyword): 'raw' (the backend without the test-time wrapper),
            'loss' (parsed task loss; ``individual_losses=True`` returns one loss per image) or
            'inference' (``test_step``; returns the predictions). Other keywords go to the mode's method.

            The frontend runs once on the batch and the backend per image, so with unfrozen norms the
            frontend's normalisation statistics come from the whole batch. Users who need exact per-image
            behaviour including norms should run ``feature_frontend`` per image too.
            """
            if mode == 'raw':
                return self._backend_raw(data, **kwargs)
            if mode == 'loss':
                return self._backend_loss(data, **kwargs)
            if mode == 'inference':
                return self._backend_inference(data, **kwargs)
            raise ValueError(f"backend: mode must be one of 'raw', 'loss', 'inference'; got {mode!r}")

        def _backend_inference(self, data):
            return self.test_step(data)

        def _backend_raw(self, data):
            reason = _raw_unsupported_reason(self)
            if reason:
                raise NotImplementedError(
                    f"backend(mode='raw') is not available for {type(self).__name__}: raw (tensor-mode) output "
                    f"does not work because OpenMMLab's own forward(mode='tensor') is broken for this model "
                    f"family ({reason}). Use backend(mode='loss') or backend(mode='inference') instead.")
            return self(data['inputs'], data['data_samples'])

        def get_single_input_loss(self, x, s):
            return self.parse_losses(self.loss(x, [s]))[0]

        def _backend_loss(self, data, individual_losses: bool = False):
            if individual_losses:
                # Batch-1 items either way: the Split*Features containers yield out[i:i+1]; the bare
                # preprocessed batch the frontend returns at cut_point=0 is split the same way.
                inputs = data['inputs']
                items = inputs.split(1) if isinstance(inputs, torch.Tensor) else inputs
                individual_losses = [self.get_single_input_loss(x, s)
                                     for x, s in zip(items, data['data_samples'])]
                return torch.stack(individual_losses)
            return self.parse_losses(self.loss(data['inputs'], data['data_samples']))

        new_cls.__init__ = __init__
        new_cls.cut_point = cut_point
        new_cls.extract_feat = extract_feat
        # attach only what the class does not define itself (RepPointsV2 defines prepare_checkpoint)
        for name, member in (('create_from_cfg_and_checkpoint', create_from_cfg_and_checkpoint),
                             ('prepare_checkpoint', prepare_checkpoint),
                             ('prepare_preprocessing', prepare_preprocessing),
                             ('feature_frontend', feature_frontend),
                             ('feature_backbone', feature_backbone),
                             ('backend', backend),
                             ('_backend_inference', _backend_inference),
                             ('_backend_raw', _backend_raw),
                             ('_backend_loss', _backend_loss),
                             ('get_single_input_loss', get_single_input_loss)):
            if name not in dir(new_cls):
                setattr(new_cls, name, member)
        new_cls._cfm_package = package
        # Assigned UNCONDITIONALLY: a `not in dir(new_cls)` guard is always False for train(),
        # which every nn.Module inherits. new_cls is the generated <Pkg>Split<Name> subclass (the
        # decorated class itself only when its name already contains 'Split'), so
        # super(new_cls, self) resolves to the mm base class and its own train() runs first.
        new_cls.freeze_norms = freeze_norms_default
        new_cls.freeze_stochastic = False
        new_cls.train = _make_split_train(new_cls)
        return new_cls

    return decorator


class PassThroughPreprocessor(nn.Module):
    """The backend's data_preprocessor: returns ``data`` unchanged (the frontend has already preprocessed it)."""

    def forward(self, data, training=False):
        return data

# --------------------------------------------------------------------------------------
# Frozen-task-model norm handling.
#
# MECHANISM lives on the split model (NetworkSplitter attaches a train() override);
# POLICY lives with whoever is training. The splitter defaults to freeze_norms=False, so it
# stays purely structural -- anyone using it to train a split model end to end gets stock
# semantics and never needs to know the flag exists. Code that trains something else around a
# frozen task model (e.g. a feature codec at the cut) opts in by setting ``freeze_norms = True``.
#
# Mirrors mmdet's own idiom (ResNet.train() -> `if mode and self.norm_eval: m.eval()`),
# generalised from the backbone to the whole model and from _BatchNorm to every
# stat-tracking norm.
# --------------------------------------------------------------------------------------
def freeze_norm_layers(task_model):
    """Put every stat-tracking norm layer into eval mode.

    Uses ``.eval()`` only, never ``track_running_stats = False``: that attribute is a
    construction-time selector ("always use batch statistics"), not a freeze switch, and changing
    it on a built InstanceNorm makes it normalise from the input and overwrite its running stats.
    You rarely call this directly: set ``freeze_norms = True`` on the split model and its own
    ``train()`` applies it on every mode change.

    Matches ``_NormBase`` (BatchNorm1d/2d/3d and SyncBatchNorm -- a *sibling* subclass of
    _BatchNorm, so ``isinstance(m, nn.BatchNorm2d)`` misses it) plus ``_InstanceNorm``.
    """
    for mod in task_model.modules():
        if isinstance(mod, (_NormBase, _InstanceNorm)):
            mod.eval()


# Module types whose randomness freeze_stochastic turns off by putting the module itself in eval mode: torch's dropout
# layers and MultiheadAttention by type, the rest by class name along the MRO, so no toolbox has to be imported here.
# freeze_stochastic_layers' docstring lists what is caught and what is not (README.md links to it); keep it in step.
STOCHASTIC_LAYER_NAMES = ('DropPath', 'DropBlock', 'DropBlock2d', 'PatchDropout')


def _is_stochastic_layer(module: nn.Module) -> bool:
    return (isinstance(module, (_DropoutNd, nn.MultiheadAttention))
            or any(c.__name__ in STOCHASTIC_LAYER_NAMES for c in type(module).__mro__))


def freeze_stochastic_layers(task_model):
    """Put the task model's random layers into eval mode, so that a ``.train()`` call reaching a frozen task model
    leaves what it computes unchanged.

    You rarely call this directly: set ``freeze_stochastic = True`` on the split model and its own ``train()``
    applies it on every mode change. The data preprocessor's training-only batch augmentations are not touched: a
    frontend in training mode applies them, as the unsplit model does.

    Caught (``_is_stochastic_layer``):

    - torch's dropout layers (``Dropout``, ``Dropout1d``, ``Dropout2d``, ``Dropout3d``, ``AlphaDropout``,
      ``FeatureAlphaDropout``) and their subclasses, MMCV's ``Dropout`` among them;
    - torch's ``MultiheadAttention`` and its subclasses, whose attention dropout it turns off (MMCV's
      ``MultiheadAttention`` wraps one: the DETR family, the Mask2Former and MaskFormer heads);
    - any layer whose class, or a parent class, is named ``DropPath`` (stochastic depth: MMCV's, used across the five
      toolboxes, and timm's), ``DropBlock`` (MMDetection's), ``DropBlock2d`` or ``PatchDropout`` (timm's).

    Not caught, because the randomness is written into a larger module's own code rather than kept in a layer of its
    own:

    - dropout called as a function inside a module, switched by that module's training mode: the attention dropout of
      MMPretrain's ``MultiheadAttention`` (ViT and the other vision transformers, ``attn_drop_rate``) and of Twins,
      DenseNet's ``drop_rate`` (MMPretrain), and the vision-language fusion layers of GLIP and GroundingDINO;
    - other training-only randomness: the random graph edges of MMPretrain's Vision GNN (``Vig``), and the denoising
      queries of DINO and DDQ-DETR;
    - randomness in eval mode too: the random starting bases of MMSegmentation's ``LightHamHead`` (SegNeXt), and the
      random proposal samplers in two-stage detectors' losses.

    Neither this nor ``freeze_norms`` covers MMSegmentation's ``EMAHead`` (EMANet), which updates its stored bases in
    training mode. Keeping the task model in eval mode avoids all of these.
    """
    for mod in task_model.modules():
        if _is_stochastic_layer(mod):
            mod.eval()


@contextmanager
def task_model_mode(task_model, *, training: bool):
    """Temporarily put the task model in loss (``training=True``) or inference (``False``) mode.

    The previous mode is restored on exit, also when the body raises (the exception propagates
    unchanged). Both directions go through the split model's own ``train()``, which re-applies the
    norm freeze whenever ``freeze_norms`` is set.

    Usage::

        with task_model_mode(model, training=False):
            preds = model.backend(features, mode='inference')
    """
    was = task_model.training
    task_model.train(training)
    try:
        yield
    finally:
        task_model.train(was)


def _as_image(image) -> torch.Tensor:
    """A path, an HWC array (as cv2.imread gives) or a CHW tensor -> a CHW uint8 tensor, channels as given."""
    if isinstance(image, (str, os.PathLike)):
        import cv2
        array = cv2.imread(os.fspath(image))
        if array is None:
            raise FileNotFoundError(f'dummy_pipeline: cannot read an image from {os.fspath(image)!r}')
        image = array
    if isinstance(image, torch.Tensor):
        if image.dim() != 3:
            raise ValueError(f'dummy_pipeline: an image tensor must be (C, H, W), got {tuple(image.shape)}')
        return image
    import numpy as np
    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f'dummy_pipeline: an image array must be (H, W, C), got {array.shape}')
    return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)


def dummy_pipeline(model: nn.Module, images) -> dict:
    """The smallest batch any split model runs on: ``{'inputs': [...], 'data_samples': [...]}`` for
    ``model.feature_frontend``, from images alone. For a first run, not for accuracy.

    ``images``: a list of image paths (read with OpenCV, so in BGR, the order the toolboxes' configs expect), HWC
    arrays or CHW tensors, or one of them alone. Nothing is resized, cropped or normalised here (the model's preprocessor normalises), so a
    model that needs a particular input size or more than one frame needs its own pipeline: the one in its config
    (``model.cfg``), as for any OpenMMLab model. No ground truth is made, so the batch serves ``mode='inference'`` and
    ``mode='raw'``, not ``mode='loss'``.

    Each image gets its toolbox's data sample, holding the metadata that toolbox's prediction step reads:
    - MMDetection: ``img_shape`` = ``ori_shape`` = the image size, ``scale_factor`` = (1, 1);
    - MMSegmentation and MMPretrain: ``img_shape`` = ``ori_shape`` = the image size;
    - MMPose (top-down): the whole image is the person's box (``input_center``, ``input_scale``, ``input_size``, and
      the box with score 1);
    - MMAction2: the image is a one-frame clip, (1, C, H, W) for a 2D recognizer and (1, C, 1, H, W) for a 3D one.
    """
    if isinstance(images, (str, os.PathLike)) or getattr(images, 'ndim', None) == 3:
        images = [images]                     # one image, not a list of them
    images = [_as_image(image) for image in images]
    package = getattr(model, '_cfm_package', None)
    samples = []
    if package == 'mmdet':
        from mmdet.structures import DetDataSample
        for im in images:
            h, w = im.shape[1:]
            samples.append(DetDataSample(metainfo=dict(img_shape=(h, w), ori_shape=(h, w), scale_factor=(1.0, 1.0))))
    elif package == 'mmseg':
        from mmseg.structures import SegDataSample
        samples = [SegDataSample(metainfo=dict(img_shape=tuple(im.shape[1:]), ori_shape=tuple(im.shape[1:])))
                   for im in images]
    elif package == 'mmpretrain':
        from mmpretrain.structures import DataSample
        samples = [DataSample(metainfo=dict(img_shape=tuple(im.shape[1:]), ori_shape=tuple(im.shape[1:])))
                   for im in images]
    elif package == 'mmpose':
        import numpy as np
        from mmengine.structures import InstanceData
        from mmpose.structures import PoseDataSample
        for im in images:
            h, w = im.shape[1:]
            sample = PoseDataSample(metainfo=dict(
                img_shape=(h, w), ori_shape=(h, w), input_size=np.array([w, h], dtype=np.float32),
                input_center=np.array([w / 2, h / 2], dtype=np.float32),
                input_scale=np.array([w, h], dtype=np.float32)))
            sample.gt_instances = InstanceData(bboxes=np.array([[0, 0, w, h]], dtype=np.float32),
                                               bbox_scores=np.ones(1, dtype=np.float32))
            samples.append(sample)
    elif package == 'mmaction':
        from mmaction.structures import ActionDataSample
        three_d = any(c.__name__ == 'Recognizer3D' for c in type(model).__mro__)
        images = [im[None, :, None] if three_d else im[None] for im in images]
        samples = [ActionDataSample() for _ in images]
    else:
        raise TypeError(f'dummy_pipeline: {type(model).__name__} is not a split model of a supported toolbox '
                        f'(its package is {package!r})')
    return {'inputs': images, 'data_samples': samples}


def to_device(data_sample:Union[dict,torch.Tensor], device):
    # The types that support .to(device): tensors and every mm library's data samples, which all derive from
    # mmengine's BaseDataElement (DetDataSample, SegDataSample, mmpretrain's DataSample, PoseDataSample, ...).
    _movable_types = (torch.Tensor, BaseDataElement)

    if isinstance(data_sample, dict):
        for k,v in data_sample.items():
            if isinstance(v, _movable_types):
                data_sample[k] = v.to(device)
            elif isinstance(v, list):
                new_v = [to_device(v2, device) for v2 in v]
                data_sample[k] = new_v
            else:
                print(f'{k} could not be sent to {device}')
    elif isinstance(data_sample, _movable_types):
        data_sample = data_sample.to(device)
    elif isinstance(data_sample, list):
        data_sample = [to_device(v, device) for v in data_sample]
    else:
        print(f'input could not be sent to {device}')
    return data_sample
