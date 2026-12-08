# CFM-Model-Zoo

A library of split vision models for compression for machines (CFM), also known as split computing, feature coding or
task-aware compression. Each model is split at a backbone **cut point** into a **frontend** (preprocessing and the
backbone up to the cut) and a **backend** (the rest of the backbone, the neck and the task head), so the features at
the cut can be compressed, transmitted, and turned into the task's output on the other side. The cut point is
flexible: it can be changed at run time, without rebuilding the model.

CFM-Model-Zoo is a growing corpus of split models across a range of computer vision tasks, built on the OpenMMLab
family of toolboxes and possibly extended beyond it. This release covers MMDetection (object detection, instance and
panoptic segmentation), MMSegmentation (semantic segmentation), MMPretrain (image classification), MMPose (top-down
pose estimation) and MMAction2 (video action recognition); more tasks and toolboxes will follow.

Every OpenMMLab configuration supported by the zoo with released weights is checked with those weights: its split model against the
unsplit OpenMMLab model it comes from.
[docs/verified_configs.md](docs/verified_configs.md) lists all 2,665 zoo configs of the five toolboxes and what was
verified for each. A small number of models do not support every part of the API (for example `mode='raw'`); the
table says which.

Authors: Alon Harell. Code: <https://github.com/picagrad/CFM-Model-Zoo>. Release notes: [CHANGELOG.md](CHANGELOG.md).

Quirks you may run into: [docs/known_issues.md](docs/known_issues.md).

## Install

You can use CFM-Model-Zoo from our container image, or install it yourself.

### The container image

The quickest way to start is the image `ghcr.io/picagrad/cfm-model-zoo:1.1.0-cu124`. It holds the library and
everything it needs, all five toolboxes included, at the exact versions we verified (see
[Which versions](#which-versions)), so there is nothing to build; your machine only needs an NVIDIA driver.

The repository itself is in the image, at `/opt/CFM-Model-Zoo`.

The image does not include model weights. They download the first time you build a model, so mount a cache folder to
keep them between sessions:

```bash
mkdir -p ~/.cache/mim

# A Python session, ready for the quickstarts below
docker run -it --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e CFM_MODEL_ZOO_CACHE_DIR=/cache \
  -v ~/.cache/mim:/cache ghcr.io/picagrad/cfm-model-zoo:1.1.0-cu124

# A shell, with your current folder available at /work
docker run -it --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp -e CFM_MODEL_ZOO_CACHE_DIR=/cache \
  -v ~/.cache/mim:/cache -v "$PWD":/work ghcr.io/picagrad/cfm-model-zoo:1.1.0-cu124 bash

# On a cluster with Apptainer, a shell in which your home folder (and so the weight cache) is available
apptainer shell --nv docker://ghcr.io/picagrad/cfm-model-zoo:1.1.0-cu124
```

The image is built from [`docker/Dockerfile`](docker/Dockerfile). It contains NVIDIA software; see [License](#license).

### Installing it yourself

You will need an NVIDIA driver, and a CUDA toolkit (`nvcc`) whose major version matches the CUDA build of PyTorch you
install, to build MMCV's CUDA operations. You will also need a C++ compiler, `git`, `curl`, the system libraries
OpenCV uses, and [uv](https://docs.astral.sh/uv/). On Ubuntu: `apt install build-essential git curl libgl1
libglib2.0-0`, plus the CUDA toolkit from NVIDIA.

MMCV 2.1.0 has to be built from source to get its CUDA operations, which takes about 10 minutes, so it is installed
before this package:

```bash
git clone https://github.com/picagrad/CFM-Model-Zoo.git CFM-Model-Zoo && cd CFM-Model-Zoo
uv venv --python 3.12 --seed && source .venv/bin/activate
uv pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install setuptools==69.5.1 wheel    # needed to build MMCV under Python 3.12
CUDA_HOME=/usr/local/cuda bash scripts/build_mm_libs.sh   # builds MMCV 2.1.0, installs MMDetection 3.3.0 and MMSegmentation 1.2.2
uv pip install --no-build-isolation -e ".[detection,segmentation,classification]" -c constraints-pinned.txt
```

For other GPUs or another CUDA build of PyTorch, see [Building MMCV](docs/known_issues.md#mmcv-has-to-be-compiled).

Every toolbox is optional: the library works with whichever ones are installed. The extras `detection`,
`segmentation` and `classification` install MMDetection, MMSegmentation and MMPretrain; leave out any you do not need
(`scripts/build_mm_libs.sh` installs MMDetection and MMSegmentation with MMCV).

MMPose and MMAction2 take a few more steps ([why](docs/known_issues.md#mmpose-and-mmaction2-need-extra-install-steps)):

```bash
# MMPose 1.3.2 (pose estimation)
uv pip install --no-deps mmpose==1.3.2
uv pip install json-tricks munkres matplotlib scipy cython -c constraints-pinned.txt
uv pip install --no-build-isolation xtcocotools -c constraints-pinned.txt   # builds from source, against your NumPy
# MMAction2 1.2.0 (action recognition); decord reads the video files of its configs' data pipelines
git clone --depth 1 --branch v1.2.0 https://github.com/open-mmlab/mmaction2.git ../mmaction2
uv pip install --no-deps -e ../mmaction2
python scripts/link_mmaction2_index.py   # links its model index, which an editable install lacks
uv pip install einops decord timm -c constraints-pinned.txt
```

### Which versions

The `-c` option of the install commands above decides which versions you get.

- **`-c constraints-pinned.txt`** ([`constraints-pinned.txt`](constraints-pinned.txt)) installs every package at
  exactly the version in the container image.
- **`-c constraints.txt`** ([`constraints.txt`](constraints.txt)) keeps the main packages at the container image versions
  (PyTorch 2.6.0, MMCV 2.1.0, MMEngine 0.10.7, MMDetection 3.3.0, MMSegmentation 1.2.2, MMPretrain 1.2.0, MMPose 1.3.2,
  MMAction2 1.2.0 and transformers 5.1.0, with torchvision, NumPy, OpenCV and ftfy at versions that work with them)
  and takes the newest release of everything else.

Newer versions: see [known issues](docs/known_issues.md#newer-versions-of-pytorch-or-python).

To check an install: `uv pip install pytest`, then `python -m pytest -q tests` (CPU, a few minutes; see
[tests/README.md](tests/README.md)).

## Quickstart

<!-- check: run -->
```python
from cfm_model_zoo.directory import build_split_model   # import cfm_model_zoo before mmdet (see known issues)
from cfm_model_zoo.split_utils import dummy_pipeline
from matplotlib.cbook import get_sample_data

# Downloads the OpenMMLab config and weights into the mim cache directory on first use.
model = build_split_model('faster-rcnn_r50_fpn_1x_coco', package='mmdet', cut_point=1)   # its config name on mim

image = get_sample_data('grace_hopper.jpg', asfileobj=False)   # a photo that comes with matplotlib; or your own
data = dummy_pipeline(model, [image])       # the image as it is, with the metadata the model reads

front = model.feature_frontend(data)        # preprocessing + the backbone up to the cut
print([tuple(t.shape) for t in front['inputs'].outs])   # the features a codec would compress

preds = model.backend(front, mode='inference')      # resumes at the cut; returns DetDataSamples
print(preds[0].pred_instances.bboxes.shape)
```

Every task and toolbox works the same way: only the model's config name and toolbox change.

`dummy_pipeline` only shows that a model runs; for real use, prepare the data with the model's own test pipeline (in
`model.cfg`), as for any OpenMMLab model.

Other models build the same way:

<!-- check: run -->
```python
from cfm_model_zoo.directory import build_split_model

build_split_model('upernet_r50_4xb4-160k_ade20k-512x512', package='mmseg', cut_point=1, device='cuda')
build_split_model('resnet50_8xb32_in1k', package='mmpretrain', cut_point=2)
```

`package=` is one of `'mmdet'`, `'mmseg'`, `'mmpretrain'`, `'mmpose'` and `'mmaction'`.

`source='mim'`, the default, downloads the model's config and weights into the cache on first use (`.cache/mim` in
your home folder, or `$CFM_MODEL_ZOO_CACHE_DIR`); `source='local'` uses only files already there and never downloads.

`device='cuda'` builds the model on the GPU (the default is `'cpu'`); the model moves each batch to its device
itself, and `model.to(...)` moves it later.

`checkpoint='weights.pth'` loads your own weights; for a config or a model class of your own, see
[Your own config or model class](#your-own-config-or-model-class).

## The split-model API

- `feature_frontend(data)`: preprocessing and the backbone up to the cut.
- `backend(front, *, mode)`: everything after the cut. `mode` is required:
  - `'inference'`: the predictions;
  - `'loss'`: the task loss (`individual_losses=True` gives one loss per image);
  - `'raw'`: the head's raw outputs.
- `feature_backbone(front)`: the backbone's outputs (the stages in its `out_indices`), computed from a frontend
  output.
- `model.cut_point`: where the model is split. It can change at any time, without rebuilding the model.
  - `1` (the default) up to `model.backbone.num_split_stages`: after that backbone stage;
  - `NECK_CUT` (`from cfm_model_zoo.split_utils import NECK_CUT`): after the neck. Models without a neck, and
    MMAction2 recognizers, refuse it;
  - `0`: the network is not split, and the frontend only preprocesses.

The frontend returns a dictionary with two keys: `'inputs'`, a container holding what the backend needs to resume from
the cut, and `'data_samples'`, the metadata the backend needs for inference (and, for evaluation, the ground truth). To
run split inference, pass the whole dictionary to the backend.

The container depends on the backbone and the cut (at `cut_point=0`, `'inputs'` is the preprocessed image itself):
  - `SplitResNetFeatures` (ResNet-style and CSP backbones) and `SplitSwinFeatures` (MMDetection's and
    MMSegmentation's Swin): the output stages before the cut, then the tensor at the cut, last;
  - `SplitStageFeatures`: the same, for the other backbones, with any side information the backend needs to resume (a
    spatial shape, a frame count) in `.aux`;
  - `SplitBackboneFeatures` at the last cut (the backbone's own outputs), and `SplitNeckFeatures` at the neck cut
    (every level of the neck).

  All five share one base class, `SplitFeatures`; iterating any of them gives one container per image.

## Models

Models build from their config name on mim and their toolbox (`package=`), as in the [Quickstart](#quickstart).
[docs/verified_configs.md](docs/verified_configs.md) lists the 2,665 configs we checked. A few models whose OpenMMLab
config or weights are missing or broken are built by us directly under the names listed
in [Where the weights come from](cfm_model_zoo/configs/README.md#where-the-weights-come-from).

The library splits MMDetection's detectors, MMSegmentation's segmentors, MMPretrain's image classifiers, MMPose's
top-down pose estimators and MMAction2's video recognizers. Self-supervised pretraining models, bottom-up pose
estimators, skeleton-based and audio recognizers are not split yet.

It splits 105 backbone classes, from ResNet and Swin to MobileNets, ConvNeXt, HRNet, vision transformers and
MMAction2's video backbones (the full list is `cfm_model_zoo.split_backbones.VERIFIED_BACKBONES`). For each, the
split output was compared with the backbone's own forward at every cut. A model on any other backbone raises
`TypeError` when it is built; to split it, see [Your own backbone](#your-own-backbone).

## Training

A split model trains like the unsplit one: a forward and backward pass gives the same loss, buffers and gradients,
checked with released weights. We have not tested training the task models with MMEngine's Runner.

To train something around a frozen task model, such as a codec at the cut, keep the task model in eval mode, or set
both flags before calling `.train()`:

```python
model.freeze_norms = True         # normalisation layers keep their stored statistics
model.freeze_stochastic = True    # dropout, drop-path and similar layers stay off
```

Otherwise a `.train()` call that reaches the task model (for example from a module that holds both your codec and
the task model) changes what it computes, even with every parameter frozen. Some randomness is not caught by
`freeze_stochastic`: see [`freeze_stochastic_layers`](cfm_model_zoo/split_utils.py).

## Your own config or model class

Every split model is an instance of a **Split class**, generated from the toolbox's model class and named
`<Package>Split<Class>`: `MMDetSplitFasterRCNN` is MMDetection's `FasterRCNN` with the split API added. A Split class
adds:

- `feature_frontend`, `backend`, `feature_backbone` and `cut_point` ([The split-model API](#the-split-model-api));
- `extract_feat`, replaced so that the backbone resumes at the cut;
- `create_from_cfg_and_checkpoint(cfg, checkpoint_path, device='cpu', cut_point=1)`, a class method that builds the split
  model from a config (a file or an MMEngine `Config`) and a checkpoint, with the same `allowlist` and
  `trust_checkpoint` as `build_split_model` ([Loading checkpoints](#loading-checkpoints));
- `prepare_checkpoint(checkpoint_path, cache_dir=None)`, a class method that runs before a checkpoint loads: override
  it, as a class method, to convert a checkpoint (`cache_dir` is where it may write the converted copy; by default it
  returns the path unchanged).

For your own config of a toolbox's model, import its Split class from `cfm_model_zoo.split_models`:

```python
from cfm_model_zoo.split_models import MMDetSplitFasterRCNN

model = MMDetSplitFasterRCNN.create_from_cfg_and_checkpoint('my_config.py', 'my_weights.pth', cut_point=2)
```

For a model class of your own, register it in its toolbox, as for any OpenMMLab model, and generate its Split class
with `register_split_model`:

```python
from cfm_model_zoo.split_models import register_split_model
from mmdet.models import FasterRCNN
from mmdet.registry import MODELS

@MODELS.register_module()
class MyDetector(FasterRCNN):     # its config says type='MyDetector'
    ...

MMDetSplitMyDetector = register_split_model(MyDetector)
model = MMDetSplitMyDetector.create_from_cfg_and_checkpoint('my_config.py', 'my_weights.pth', cut_point=2)
```

This works for any model class that runs training and testing the way OpenMMLab's models do:

- its backbone is `self.backbone`, of a class the library splits (see **Backbones** above, or
  [Your own backbone](#your-own-backbone));
- `loss`, `predict` and `_forward` reach the backbone only through `self.extract_feat(inputs)`, and the neck, if
  there is one, through `self.neck` when `self.with_neck`;
- its inputs are preprocessed by its `data_preprocessor`.

Remember, CFM-Model-Zoo has not tested your new split class: compare the split model's predictions, losses, and gradients, with the unsplit model's before relying on them.

### Your own backbone

A backbone class the library does not split raises `TypeError` when the model is built. To split it, write its split
mixin and register it with `register_split_backbone`. The mixin must subclass the library's driver,
`StageLoopSplitMixin`: that is how the split model's frontend and backend know how to cut and resume it. Most
backbones run a stem, then a loop over stages; for those, the mixin only says what the stem and the stages are:

```python
from cfm_model_zoo.split_backbones import register_split_backbone
from cfm_model_zoo.split_families import StageLoopSplitMixin

class MyBackboneSplitMixin(StageLoopSplitMixin):
    def _split_stem(self, s):      # what forward() does before its loop; s.x is the tensor the loop passes along
        s.x = self.stem(s.x)

    def _split_units(self):        # the stages, in order: cut_point=k splits after the k-th
        return list(self.stages)

register_split_backbone(MyBackbone, MyBackboneSplitMixin)
```

The driver's other hooks cover forward passes that do more than a plain loop:

- `_split_step(i, unit, s)`: one step of the loop, when it does more than `s.x = unit(s.x)`;
- `_split_is_out(i)`: whether stage `i` is an output (by default, whether `i` is in `self.out_indices`);
- `_split_post(i, s)`: what forward appends for an output stage (by default `s.x`);
- `_split_return(outs)`: forward's return container (by default a tuple).

Anything else that has to cross the cut, such as a spatial shape, goes in the dictionary `s.aux`. If the hooks
do not fit your forward, override `split_forward` itself (and `num_split_stages`, the number of cut points), keeping
the calls in its docstring: the frontend gets `(outs, aux)` with the cut tensor last, the backend what `forward()`
returns.

Subclasses of your backbone that inherit its forward unchanged are split too.

Registering is your statement that the split is exact: the library does not check it. Check that the frontend then the backend gives the same output as the backbone's own
`forward()` at every cut point, as the library's tests do for its own backbones.

## Loading checkpoints

PyTorch 2.6 loads checkpoints with `weights_only=True` by default, which cannot run code but refuses any object outside torch's
own safe list, and many OpenMMLab checkpoints hold more (training state, NumPy values). So `build_split_model` takes:

- `allowlist`: what a checkpoint may hold beyond torch's list, changed temporarily, only while the library loads it; afterwards torch is as
  it was. `allowlist=None` (the default) allows nothing more; `allowlist='defaults'` allows the library's list for
  OpenMMLab checkpoints, `cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS`, built to load the released checkpoints of every
  config in [docs/verified_configs.md](docs/verified_configs.md) (to use it yourself:
  `torch.serialization.safe_globals(cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS)`).
- `trust_checkpoint=True`: loads with `weights_only=False`, which may allow corrupted checkpoints to run arbitrary code. Use it only
  for checkpoints you trust.

A checkpoint that needs more than its allowlist raises `CheckpointGlobalsNotAllowed`, and suggests what to include in the allowlist.

## Models and citations

[`cfm_model_zoo/configs/README.md`](cfm_model_zoo/configs/README.md) gives the papers to cite for the models it lists,
where their weights come from, the credits for the code adapted in `cfm_model_zoo/legacy/`, and the BibTeX entries. If
you use a model through this library, please cite its papers (listed there, or on its OpenMMLab config page) and the
OpenMMLab toolboxes.

The third-party notices are in [`NOTICE`](NOTICE), which lists what comes from where, and the licence texts are in
[`third_party_licenses/`](third_party_licenses/).

## AI assistance

Parts of this codebase, including individual backbone splits, tests and documentation, were written with the assistance of an AI coding tool (Anthropic's Claude, via Claude Code). The research design, the experiments, the release decisions, and the
verification of every reported result were carried out by the author, who takes full responsibility for the code and its
correctness.

## License

The whole package (its code and configuration files) is for academic use only: see [`LICENSE`](LICENSE).
Commercial use is excluded because `cfm_model_zoo/legacy/` contains code that Swin-Transformer-Object-Detection
modified from AdelaiDet and ATSS, which are licensed for non-commercial use only. Third-party components keep their
own licences ([Models and citations](#models-and-citations)).

It distributes no pretrained weights; they are downloaded from their publishers (OpenMMLab; Microsoft's
Swin-Transformer-Object-Detection; Hugging Face, for the `bert-base-uncased` text model of GLIP and GroundingDINO)
and remain under their terms.

The container image is built on NVIDIA's CUDA base image and contains NVIDIA software, under the
[NVIDIA Deep Learning Container License](https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license)
(its text is in the image at `/NGC-DL-CONTAINER-LICENSE`) and the [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html).
This software contains source code provided by NVIDIA Corporation.

## About this repository

This repository is a public snapshot of a private research repository, updated whenever that research is ready for
publication. It contains only the parts released here, and it starts without that repository's commit history.
