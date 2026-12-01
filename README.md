# CFM-Model-Zoo

A library of split vision models for compression for machines (CFM), also known as split computing, feature coding or
task-aware compression. Each model is split at a backbone **cut point** into a **frontend** (preprocessing and the
backbone up to the cut) and a **backend** (the rest of the backbone, the neck and the task head), so the features at
the cut can be compressed, transmitted, and turned into the task's output on the other side. The cut point is
flexible: it can be changed at run time, without rebuilding the model.

CFM-Model-Zoo is a growing corpus of split models across a range of computer vision tasks, built on the OpenMMLab
family of toolboxes and possibly extended beyond it. This release covers MMDetection (object detection, instance and
panoptic segmentation), MMSegmentation (semantic segmentation), MMPretrain (image classification), MMPose (top-down
pose estimation) and MMAction2 (video action recognition); more tasks and toolboxes will follow. Every OpenMMLab
configuration supported by the zoo with released weights is checked with those weights: its split model against the
unsplit OpenMMLab model it comes from.
[docs/verified_configs.md](docs/verified_configs.md) lists all 2,665 zoo configs of the five toolboxes and what was
verified for each.

Authors: Alon Harell. Code: <https://github.com/picagrad/CFM-Model-Zoo>.

## What's new in 1.0.0

- **Three more toolboxes:** MMPretrain image classifiers, MMPose top-down pose estimators and MMAction2 recognizers
  split, on about 100 more backbone classes (ConvNets, vision transformers, HRNet, video backbones), each checked
  bit-exact against its own forward at every cut. See [Models](#models).
- **The neck cut:** `cut_point=NECK_CUT` splits after the neck, so the frontend runs the whole backbone and the neck.
- **Upstream errors corrected:** a few zoo configs whose upstream config or weights link is wrong build corrected,
  with a warning (`upstream_corrections=False` turns this off). See [Where the weights come from](#where-the-weights-come-from).
- **Checkpoint loading:** `build_split_model(..., allowlist=...)` says what a checkpoint may contain beyond torch's own
  safe list. See [Loading checkpoints](#loading-checkpoints-and-what-importing-the-library-changes).

**Breaking changes** from 0.1.x:

- **Checkpoints load with torch's own safe list only, unless you pass `allowlist`:** `build_split_model` has a new
  argument, `allowlist`, whose default `None` allows nothing beyond torch's own `weights_only` list. 0.1.x had no such
  argument and always loaded checkpoints with the library's list (`cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS`), so some
  OpenMMLab checkpoints that loaded under 0.1.x now raise `CheckpointGlobalsNotAllowed`, whose message says so; pass
  `allowlist='defaults'` for the 0.1.x behaviour.
- **The last cut** (`cut_point` = the number of backbone stages) now hands over the backbone's own, complete
  `forward()` output, post-processing included, in `SplitBackboneFeatures`; the backend runs no backbone. Predictions
  are unchanged, but the tensors at that cut can differ from 0.1.x's (for a Swin backbone they are now normalised).
  A model without a neck refuses `NECK_CUT`, since its neck cut would be that same last cut.

## Install

You can use CFM-Model-Zoo from our container image, or install it yourself.

### The container image

The quickest way to start is the image `ghcr.io/picagrad/cfm-model-zoo:1.0.0-cu124`. It holds the library and
everything it needs, all five toolboxes included, at the exact versions we verified (see
[Which versions](#which-versions)), so there is nothing to build. The repository itself is in the image, at
`/opt/CFM-Model-Zoo`, so you can read and edit the code and run the examples. Your machine only needs an NVIDIA driver.

The image does not include model weights. They download the first time you build a model, so mount a cache folder to
keep them between sessions:

```bash
# A Python session, ready for the quickstarts below
docker run -it --rm --gpus all -v ~/.cache/mim:/root/.cache/mim ghcr.io/picagrad/cfm-model-zoo:1.0.0-cu124

# A shell, with your current folder available at /work
docker run -it --rm --gpus all -v ~/.cache/mim:/root/.cache/mim -v "$PWD":/work ghcr.io/picagrad/cfm-model-zoo:1.0.0-cu124 bash

# On a cluster with Apptainer, a shell in which your home folder (and so the weight cache) is available
apptainer shell --nv docker://ghcr.io/picagrad/cfm-model-zoo:1.0.0-cu124
```

The image is built from [`docker/Dockerfile`](docker/Dockerfile). It contains NVIDIA software; see [License](#license).

### Installing it yourself

You will need an NVIDIA driver, and a CUDA toolkit (`nvcc`) whose major version matches the CUDA build of PyTorch you
install, to build MMCV's CUDA operations. You will also need a C++ compiler, `git`, `curl`, the system libraries
OpenCV uses, and [uv](https://docs.astral.sh/uv/). On Ubuntu: `apt install build-essential git curl libgl1
libglib2.0-0`, plus the CUDA toolkit from NVIDIA.

MMCV has to be built from source to get its CUDA operations, which takes about 12 minutes, so it is installed before
this package:

```bash
git clone https://github.com/picagrad/CFM-Model-Zoo.git CFM-Model-Zoo && cd CFM-Model-Zoo
uv venv --python 3.12 --seed && source .venv/bin/activate
uv pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install setuptools==69.5.1 wheel    # needed to build MMCV under Python 3.12
CUDA_HOME=/usr/local/cuda bash scripts/build_mm_libs.sh   # builds MMCV 2.1.0, installs MMDetection 3.3.0 and MMSegmentation 1.2.2
uv pip install --no-build-isolation -e ".[detection,segmentation]" -c constraints-pinned.txt
```

`scripts/build_mm_libs.sh` builds MMCV for the GPU generations Turing to Hopper (`TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;9.0"`;
edit it for others). For another CUDA build of PyTorch, change the `--index-url` (PyTorch 2.6.0 also comes for
`cu118` and `cu126`) and use a matching CUDA toolkit.

Every toolbox is optional: the library imports a toolbox only when you build one of its models, so install only the
ones you need (an MMPretrain model, for example, builds and predicts without MMDetection or MMSegmentation). The
commands above install MMDetection and MMSegmentation, since `scripts/build_mm_libs.sh` installs them with MMCV,
which every toolbox needs; to leave them out, build MMCV the same way without them and drop the `detection` and
`segmentation` extras.

The other three toolboxes install after the commands above. MMPretrain is an extra of this package. MMPose and
MMAction2 are installed without their declared dependencies, which do not install cleanly beside it (MMPose's
`chumpy` does not build on Python 3.12, and MMAction2 asks for `opencv-contrib-python` beside the `opencv-python` MMCV
already uses), and MMAction2 from its repository, because its PyPI release lacks one of its own modules:

```bash
# MMPretrain 1.2.0 (image classification)
uv pip install --no-build-isolation -e ".[classification]" -c constraints-pinned.txt
# MMPose 1.3.2 (pose estimation)
uv pip install --no-deps mmpose==1.3.2
uv pip install json-tricks munkres matplotlib scipy cython -c constraints-pinned.txt
uv pip install --no-build-isolation xtcocotools -c constraints-pinned.txt   # builds from source, against your NumPy
# MMAction2 1.2.0 (action recognition); decord reads the video files of its configs' data pipelines
git clone --depth 1 --branch v1.2.0 https://github.com/open-mmlab/mmaction2.git ../mmaction2
uv pip install --no-deps -e ../mmaction2
python scripts/link_mmaction2_index.py   # links its model index, which an editable install lacks (see below)
uv pip install einops decord timm -c constraints-pinned.txt
```

An editable install of MMAction2 gets no model index (its `setup.py` adds one only to a wheel or a `setup.py develop`
install), and without it a model cannot be built from its config name. `scripts/link_mmaction2_index.py` fixes this
by pointing at the repository's own `configs/` and `model-index.yml`; it changes nothing for an install that already
has an index.

### Which versions

The `-c` option of the install commands above decides which versions you get.

- **`-c constraints-pinned.txt`** ([`constraints-pinned.txt`](constraints-pinned.txt)) installs every package at
  exactly the version we verified the library with. Use it when you want results you can rely on; it is also what the
  container image holds.
- **`-c constraints.txt`** ([`constraints.txt`](constraints.txt)) keeps the main packages at the verified versions
  (PyTorch 2.6.0, MMCV 2.1.0, MMEngine 0.10.7, MMDetection 3.3.0, MMSegmentation 1.2.2, MMPretrain 1.2.0, MMPose 1.3.2,
  MMAction2 1.2.0 and transformers 5.1.0) and takes the newest release of everything else. It will most likely work, but we have not checked that exact
  combination. We plan to support wider ranges of versions as we test them.

Leaving out `-c` altogether installs the newest versions the library's requirements allow.

The quickstarts below pass with both sets. The flexible set was also installed from scratch, by these exact steps, in a
clean Ubuntu 22.04 container with CUDA 12.4 (in December 2026), and tested on CPU and on an NVIDIA RTX 3080 Ti.

## Quickstart

### Detection

<!-- check: run -->
```python
from mmengine.dataset import Compose, pseudo_collate
from mmdet.utils import get_test_pipeline_cfg
from cfm_model_zoo.directory import build_split_model

# Downloads the OpenMMLab config and weights into the mim cache directory on first use.
model = build_split_model('MMDetSplitFasterRCNNR50', cut_point=1, source='mim')

pipeline = Compose(get_test_pipeline_cfg(model.cfg))
data = pseudo_collate([pipeline(dict(img_path='demo.jpg', img_id=0))])   # demo.jpg: any image you supply

front = model.feature_frontend(data)        # preprocessing + the backbone up to the cut
print([tuple(t.shape) for t in front['inputs'].outs])   # the features a codec would compress

preds = model.backend(front, mode='inference')      # resumes at the cut; returns DetDataSamples
print(preds[0].pred_instances.bboxes.shape)
```

### Segmentation

<!-- check: run -->
```python
from mmengine.dataset import Compose, pseudo_collate
from cfm_model_zoo.directory import build_split_model

model = build_split_model('MMSegSplitUPerNetR50', cut_point=1, source='mim')

pipeline = Compose([t for t in model.cfg.test_pipeline if t['type'] != 'LoadAnnotations'])
data = pseudo_collate([pipeline(dict(img_path='demo.jpg'))])

preds = model.backend(model.feature_frontend(data), mode='inference')
print(preds[0].pred_sem_seg.data.shape)
```

### Classification, pose and action recognition

<!-- check: run -->
```python
from mmengine.dataset import Compose, pseudo_collate
from mmengine.registry import init_default_scope
from cfm_model_zoo.directory import build_split_model

# The other toolboxes' models build from their mim config names, with package= naming the toolbox
model = build_split_model('resnet50_8xb32_in1k', package='mmpretrain', cut_point=2, source='mim')

init_default_scope('mmpretrain')                     # the pipeline's transforms are MMPretrain's
pipeline = Compose(model.cfg.test_dataloader.dataset.pipeline)
data = pseudo_collate([pipeline(dict(img_path='demo.jpg'))])

preds = model.backend(model.feature_frontend(data), mode='inference')
print(preds[0].pred_label)
```

MMPose (`package='mmpose'`) and MMAction2 (`package='mmaction'`) models build the same way. A split pose model predicts
without test-time flipping (`test_cfg.flip_test`), with a warning: past a cut its inputs are features, and flipped
features are not the features of the flipped image.

### Plain MMDetection / MMSegmentation

The Split classes are registered with MMEngine, so a rewritten config works with the usual mm APIs:

<!-- check: run -->
```python
from mmengine import Config
from mmdet.apis import init_detector
from cfm_model_zoo.directory import resolve_model_files
from cfm_model_zoo.split_models import to_split_config

files = resolve_model_files('MMDetSplitFasterRCNNR50', source='mim')   # or any mmdet config and checkpoint
cfg = to_split_config(Config.fromfile(files.config), cut_point=2, package='mmdet')
model = init_detector(cfg, files.checkpoint, device='cpu')
print(type(model).__name__, model.cut_point)               # MMDetSplitFasterRCNN 2
```

Use `mmseg.apis.init_model` the same way, with `package='mmseg'`. A saved `model.cfg` rebuilds on its own: its
`custom_imports` loads the Split classes.

### The split-model API

- `feature_frontend(data)`: preprocessing and the backbone up to the cut; returns the features at the cut.
- `backend(front, *, mode)`: everything after the cut. `mode` is required: `'inference'` (predictions), `'loss'` (the
  task loss; `individual_losses=True` gives one loss per image) or `'raw'` (the head's raw outputs). Any other mode
  raises `ValueError`.
- `feature_backbone(front)`: the full set of backbone features from a frontend output.
- `model.cut_point`: where the split is; set it to move the split at run time: 0 to the number of backbone stages
  (`model.backbone.num_split_stages`), or `NECK_CUT` (`from cfm_model_zoo.split_utils import NECK_CUT`) to split after
  the neck. At the last backbone cut the frontend hands over the backbone's own, complete output
  (`SplitBackboneFeatures`), and the backend runs no backbone. A model without a neck refuses `NECK_CUT`, and so does
  an MMAction2 recognizer, whose neck runs inside the recognizer with the data samples.
- The frontend output (`front['inputs']`) is a container holding the features at the cut, in `.outs`. Which one
  depends on the backbone and the cut:
  - `SplitResNetFeatures` (ResNet-style and CSP backbones) and `SplitSwinFeatures` (Swin), as in 0.1.x: the output
    stages before the cut, then the tensor at the cut, last;
  - new in 1.0.0, `SplitStageFeatures`: the same, for the backbones added in 1.0.0, with the little state the backend
    needs to resume (a spatial shape, a frame count) in `.aux`;
  - new in 1.0.0, `SplitBackboneFeatures`, at the last cut: the backbone's own outputs (see above);
  - new in 1.0.0, `SplitNeckFeatures`, at the neck cut: every level of the neck.

  In 1.0.0 all five share one base class, `SplitFeatures`; iterating any of them gives one container per image.
- `'raw'` is not available for GroundingDINO, GLIP and the MaskFormer / Mask2Former segmentors, because OpenMMLab's own
  `forward(mode='tensor')` is broken for them; `'loss'` and `'inference'` work.

## Models

Every registered model is named `<Package>Split<Method><Backbone>`, for example `MMDetSplitFasterRCNNR50` or
`MMSegSplitUPerNetSwinT`:

- **Package:** `MMDet` or `MMSeg` (the registered names cover MMDetection and MMSegmentation; the other toolboxes'
  models build from their mim config names, below).
- **Method:** the detector's class name in MMDetection. MMSegmentation's segmentors all share the class
  `EncoderDecoder`, so for them it is the method's name in MMSegmentation's model zoo, followed by the decode head
  when that method comes with several (`MMSegSplitKNetUPerR50`).
- **Backbone:** `R50`, `R101`, `X101`, `SwinT`, `SwinS`, `SwinB` or `SwinL`.

The full list, with the papers to cite for each model, is in
[`cfm_model_zoo/configs/README.md`](cfm_model_zoo/configs/README.md); in code, `cfm_model_zoo.directory.detectors` and
`segmentors` hold the same names. The split classes themselves are named `<Package>Split<Class>`
(`MMDetSplitFasterRCNN`, `MMSegSplitEncoderDecoder`, `MMPretrainSplitImageClassifier`) and the split backbones
`<Package>Split<Backbone>` (`MMDetSplitResNet`, `MMPoseSplitHRNet`), with `<Package>` one of `MMDet`, `MMSeg`,
`MMPretrain`, `MMPose` and `MMAction`.

- **Any other config:** every config on mim of the five toolboxes also builds, with
  `build_split_model('<config name>', package='mmdet', source='mim')` (`package=` one of `'mmdet'`, `'mmseg'`,
  `'mmpretrain'`, `'mmpose'`, `'mmaction'`). A model type we have not tested prints a warning.
- **Model types of the other toolboxes:** MMPretrain's `ImageClassifier`, MMPose's `TopdownPoseEstimator`, and
  MMAction2's `Recognizer2D` and `Recognizer3D`. Self-supervised pretraining models, bottom-up pose estimators,
  skeleton-based and audio recognizers are not split yet.
- **Cut points:** `cut_point=0` splits after preprocessing; `cut_point=k` splits after the k-th backbone stage;
  `cut_point=NECK_CUT` splits after the neck (see [The split-model API](#the-split-model-api)).
- **Backbones:** 105 backbone classes across the five toolboxes, from the ResNet and Swin families to MobileNets,
  ConvNeXt, HRNet, vision transformers (ViT, DeiT, BEiT, EVA-02, MViT, XCiT and others) and MMAction2's video
  backbones, plus subclasses that inherit one of those forward passes unchanged (for example `ResNetV1d`, `ResNeXt`).
  `cfm_model_zoo.split_backbones.VERIFIED_BACKBONES` and `VERIFIED_BY_NAME` list them. For every one, the split output
  was compared with the backbone's own forward at every cut. Any other backbone raises `TypeError` when the model is
  built.
- **Training:** supported with limitations. One forward and backward pass through the split model gives the same
  loss, buffers and gradients as the unsplit model, checked with released weights for every config new to 1.0.0 at
  every cut, and at the new neck cut for the MMDetection and MMSegmentation configs that release 0.1.1 had already
  checked at its cuts. Full training schedules run by MMEngine's Runner are not yet tested.
- **Verification:** every zoo config of the five toolboxes, with the split-versus-unsplit check done for it, is listed
  in [docs/verified_configs.md](docs/verified_configs.md).

## Loading checkpoints, and what importing the library changes

- **transformers 5.x:** on import, the library adds to `transformers.modeling_utils` the few names that MMDetection's
  BERT wrapper (GLIP, GroundingDINO) and MMPretrain's multimodal models import from there and that transformers 5 moved
  (`apply_chunking_to_forward`, `prune_linear_layer`, `GenerationMixin`, `PretrainedConfig`), and a stub for the one it
  removed (`find_pruneable_heads_and_indices`, which raises if called; only BLIP's head pruning uses it). Names that
  are already there are left alone. Nothing else outside this library is changed.
- **torch.load:** `torch.load(weights_only=True)`, PyTorch 2.6's default, rejects any object outside torch's own safe
  list. Many OpenMMLab checkpoints hold training state that needs more (MMEngine's `HistoryBuffer` and `MessageHub`,
  NumPy arrays and scalars). `build_split_model(..., allowlist=...)` says what a checkpoint may contain beyond torch's
  list, and only while the library loads it; afterwards torch is as it was:
  - `allowlist=None` (the default): nothing more;
  - `allowlist='defaults'`: the library's list for OpenMMLab checkpoints, `cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS`;
  - a list of classes or functions, with `'defaults'` among them to add the library's list.

  To read such a checkpoint yourself, wrap `torch.load` in
  `torch.serialization.safe_globals(cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS)`.
- **A checkpoint that needs more than its allowlist allows** raises `cfm_model_zoo.directory.CheckpointGlobalsNotAllowed`,
  naming the file, what it needs, and the allowlist that would load it. Under the default it also says the default
  changed in 1.0.0: 0.1.x had no `allowlist` argument and always allowed the library's list. Checkpoints may instead be loaded with
  `build_split_model(..., trust_checkpoint=True)` (also on `create_from_cfg_and_checkpoint`), which reads them with
  `torch.load(weights_only=False)`. However, this allows that checkpoint to run arbitrary code: only use it for
  trusted checkpoints!

## Where the weights come from

- **OpenMMLab (mim), `source='mim'`:** downloaded once into the cache directory and checked against the server's file
  size. The cache is mim's own (`.cache/mim` in your home directory), or `$CFM_MODEL_ZOO_CACHE_DIR`.
- **DDQ-DETR (ResNet-50, Swin-L), `source='mim'`:** OpenMMLab's weights, downloaded from OpenMMLab's server into the
  cache directory and checked against their size and sha256. Their configs ship with this package, because
  MMDetection 3.3.0's mim index points these two models at configs that do not exist.
- **RepPointsV2, `source='mim'`:** the Mask RepPoints V2 Swin-T 3x weights released by Microsoft's
  [Swin-Transformer-Object-Detection](https://github.com/SwinTransformer/Swin-Transformer-Object-Detection) (there is
  no mim entry), downloaded into the cache directory and checked against their size and sha256. Their Swin keys are
  converted for the port in `legacy/` when the model is built; the converted copy is written into the cache directory
  and reused while the source file is unchanged. An already converted file, e.g. a previous output of this conversion
  (its name ends in `_converted.pth` or `_converted-<8 hex digits>.pth`), can be passed as it is:
  `build_split_model('MMDetSplitRepPointsV2MaskDetectorSwinT', cut_point=1, source='local',
  checkpoint='/path/to/file_converted.pth')`.
- **Upstream errors, corrected (raw mim config names), with a warning:** `convnext-large_3rdparty_in21k` and
  `convnext-xlarge_3rdparty_in21k` (mmpretrain's configs inherit convnext-base; corrected configs ship with this
  package) and `vit-small-p16_videomaev2-vit-g-dist-k710-pre_16x4x1_kinetics-400` (mmaction2's metafile points it at the
  vit-base weights; the vit-small file its README links is downloaded instead). Six more have a typo in their
  metafile's weights URL, so mim cannot download them; the same file comes from the corrected URL:
  `convnextv2-tiny_spark-pre_300e_in1k`, `td-hm_vipnas-mbv3_8xb64-210e_coco-256x192`,
  `tpn-tsm_imagenet-pretrained-r50_8xb8-1x1x8-150e_sthv1-rgb`, `pspnet_r101-d8_4xb2-80k_cityscapes-769x769`,
  `pspnet_r50-d8-rsb_4xb2-adamw-80k_cityscapes-512x1024` and `rtmo-m_16xb16-700e_crowdpose-640x640` (whose model type
  the library does not split yet; the correction serves `resolve_model_files`). The weights are OpenMMLab's, checked against their size
  and sha256 (`cfm_model_zoo.directory.UPSTREAM_CORRECTIONS`). To use the upstream files as they are
  (should upstream fix them, or your use needs them), pass `upstream_corrections=False`.
- **`source='local'`:** files already on disk only. This library never downloads under it, for a registered name and a
  raw mim config name alike; a missing file is an error that says to pass `source='mim'`. One exception, under either
  source: GLIP and GroundingDINO build their BERT language model (`bert-base-uncased`) through transformers, which
  downloads it from the Hugging Face Hub on first use and caches it there.

Every download verifies the server's TLS certificate. If verification fails (an outdated CA bundle, or a proxy that
re-signs TLS), `cfm_model_zoo.directory.CertificateVerificationFailed` is raised at once, naming the host and the fix:
`pip install -U certifi`, or `REQUESTS_CA_BUNDLE` pointing at your proxy's CA. `check_certificate=False` skips
verification at your own risk. Any other TLS error is treated as a network error and retried.

This library distributes no weights; downloaded weights remain under their publishers' terms.

## Models and citations

[`cfm_model_zoo/configs/README.md`](cfm_model_zoo/configs/README.md) lists every registered model, the papers to cite
for each, the credits for the code adapted in `cfm_model_zoo/legacy/`, and the BibTeX entries. If you use a model
through this library, please cite the papers listed for it there, and the OpenMMLab toolboxes. The third-party notices
are in [`NOTICE`](NOTICE), which lists what comes from where, and the licence texts are in
[`third_party_licenses/`](third_party_licenses/).

## AI assistance

Parts of this codebase, including its tests and documentation, were written with the assistance of an AI coding tool
(Anthropic's Claude, via Claude Code). The research design, the experiments, the release decisions, and the
verification of every reported result were carried out by the author, who takes full responsibility for the code and its
correctness.

## License

The whole package (its code and configuration files) is for academic use only: see [`LICENSE`](LICENSE). It distributes
no pretrained weights; they are downloaded from their publishers (OpenMMLab; Microsoft's
Swin-Transformer-Object-Detection) and remain under their terms. Third-party components keep their own licences; their
texts are in `third_party_licenses/`, and [`NOTICE`](NOTICE) lists what comes from where. Commercial use is excluded
because `cfm_model_zoo/legacy/` contains code that Swin-Transformer-Object-Detection modified from AdelaiDet and ATSS,
which are licensed for non-commercial use only.

The container image is built on NVIDIA's CUDA base image and contains NVIDIA software, under the
[NVIDIA Deep Learning Container License](https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license)
(its text is in the image at `/NGC-DL-CONTAINER-LICENSE`) and the [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html).
This software contains source code provided by NVIDIA Corporation.

## About this repository

This repository is a public snapshot of a private research repository, updated whenever that research is ready for
publication. It contains only the parts released here, and it starts without that repository's commit history.
