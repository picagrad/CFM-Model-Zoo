# Known issues

This page lists issues or quirks you may run into when installing or using CFM-Model-Zoo, and what to do about each. Most
come from the OpenMMLab toolboxes the library builds on (MMCV, MMEngine, MMDetection, MMSegmentation, MMPretrain,
MMPose and MMAction2) rather than from the library itself. The installation issues do not affect an install that
follows the [README](../README.md) exactly.

## Installing

### MMCV has to be compiled

Every OpenMMLab toolbox needs MMCV, and this library needs MMCV 2.1.0 with its CUDA operations. MMCV publishes
ready-built packages of 2.1.0 only for PyTorch 2.0 and 2.1, so with the PyTorch versions this library uses you have to
compile it yourself. The README's install does this with [`scripts/build_mm_libs.sh`](../scripts/build_mm_libs.sh),
which takes approximately 10 minutes on our machine.

- **Which GPUs:** the script compiles MMCV for NVIDIA's Turing, Ampere, Ada Lovelace and Hopper GPUs (the line
  `TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;9.0"`). For another GPU, add its compute capability to that line. The library
  has been tested on an RTX 2080 Ti, an RTX 3080 Ti and an H100. Blackwell GPUs (the RTX 50 series, B200) are the
  exception: they need CUDA 12.8 or later, for which PyTorch 2.6.0 is not built, so they need a newer PyTorch
  ([Newer versions of PyTorch or Python](#newer-versions-of-pytorch-or-python)), which we have not verified.
- **The CUDA toolkit:** PyTorch's package brings the CUDA libraries it runs with, but not the CUDA compiler (`nvcc`)
  that compiling MMCV needs. So you need a CUDA toolkit installed separately, with the same major version as your
  PyTorch's CUDA build: from NVIDIA, or by working inside one of NVIDIA's `nvidia/cuda:<version>-devel` container
  images, which include it.
- **Which CUDA version:** the README installs PyTorch built for CUDA 12.4. For another build, change the
  `--index-url` of the PyTorch install (PyTorch 2.6.0 also comes for CUDA 11.8 and 12.6: `cu118`, `cu126`), and use a
  matching CUDA toolkit.

### MMPose and MMAction2 need extra install steps

The README installs MMPose and MMAction2 differently from the other toolboxes:

- **Without their declared dependencies (`--no-deps`):** some of those do not install alongside this library. MMPose
  asks for `chumpy`, which does not build on Python 3.12, and MMAction2 asks for `opencv-contrib-python`, which
  conflicts with the `opencv-python` that MMCV uses. The README then installs the dependencies they actually need.
- **MMPose's `xtcocotools` is compiled** against the NumPy you have installed, so that the two match.
- **MMAction2 comes from its GitHub repository**, because its package on PyPI is missing one of its own modules.
- **MMAction2's model index:** installed as the README does (`uv pip install -e`), MMAction2 cannot find its models by
  config name, because its setup script adds its list of models only when it builds a regular package.
  [`scripts/link_mmaction2_index.py`](../scripts/link_mmaction2_index.py) points it at the list in the repository. It
  changes nothing if the list is already there.

### Newer versions of PyTorch or Python

The library is verified with Python 3.12 and PyTorch 2.6.0, the versions the README installs. In December 2026 we
also installed it with newer versions, up to PyTorch 2.15 and Python 3.15, ran its tests and the README's examples,
and compared MMCV's CUDA operations with the verified install. Everything passed, with the changes below. You make
them yourself: the README's install does not include them.

- **PyTorch 2.7 and later: a newer setuptools.** Replace `setuptools==69.5.1` with `"setuptools>=77.0.3,<82"`. Recent
  PyTorch versions need setuptools 77.0.3 or later, and setuptools 82 removed `pkg_resources`, which `openmim` (the
  tool this library uses to download OpenMMLab models) still imports. Tested with PyTorch 2.7 to 2.15.
- **PyTorch 2.14 and later: compile MMCV as C++20.** MMCV 2.1.0's build asks the compiler for C++17, and PyTorch 2.14
  needs C++20, so the build fails. In `scripts/build_mm_libs.sh`, after the line `git checkout v2.1.0`, add:

  ```bash
  sed -i 's/-std=c++17/-std=c++20/' setup.py
  ```

  Tested with PyTorch 2.14.1 and 2.15.0.
- **Python 3.13 and later: fix three install scripts.** The `setup.py` of MMCV 2.1.0, `xtcocotools` 1.14.3 and
  MMAction2 1.2.0 fail with a `KeyError` while reading their own version number, because Python 3.13 changed how
  `locals()` behaves ([PEP 667](https://peps.python.org/pep-0667/)). In each, the function `get_version()` runs
  `exec(compile(f.read(), version_file, 'exec'))` and then reads `locals()[...]`. Have it run the code in a
  dictionary and read from that instead:

  ```python
  ns = {}
  exec(compile(f.read(), version_file, 'exec'), ns)
  return ns['__version__']        # xtcocotools also reads ns['short_version']
  ```

  Make the change in MMCV's `setup.py` after `git checkout v2.1.0` in `scripts/build_mm_libs.sh`, and in
  MMAction2's after cloning it. For `xtcocotools`, download its source (`pip download --no-binary :all: --no-deps
  xtcocotools==1.14.3`), unpack it, edit its `setup.py`, and install it from that folder with
  `uv pip install --no-build-isolation <folder>`. Tested with Python 3.13, 3.14 and 3.15.
- **Python 3.14 and later: MMDetection's `init_detector` and similar helpers fail.** MMEngine calls
  `pkgutil.find_loader`, which Python 3.14 removed. MMDetection's `init_detector`, MMSegmentation's `init_model` and
  MMEngine's `Runner` then fail with `AttributeError: module 'pkgutil' has no attribute 'find_loader'`. This library's
  `build_split_model` does not call it, so the library itself works.
- **Docker images built on NVIDIA's CUDA 12.9 image, on a GeForce GPU:** CUDA fails with error 804. The CUDA 12.9 image
  contains its own copy of NVIDIA's driver library, which works only on data-centre GPUs. Make the host's driver load
  first: `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH`.

## Using the library

### A warning that a toolbox was imported before `cfm_model_zoo`

transformers 5 moved or removed a few functions that MMDetection's GLIP and GroundingDINO models and MMPretrain's
multimodal models import. When you import `cfm_model_zoo`, it puts them back in `transformers.modeling_utils`
(`apply_chunking_to_forward`, `prune_linear_layer`, `GenerationMixin` and `PretrainedConfig`, plus a stand-in for
`find_pruneable_heads_and_indices` that raises an error if called; only BLIP's head pruning uses it). It changes
nothing else outside the library.

If a toolbox was imported first, this may come too late; the library warns you when `mmdet` was. Import
`cfm_model_zoo` (or anything from it) before `mmdet`, `mmseg` and the other toolboxes.

### `CheckpointGlobalsNotAllowed` when loading a checkpoint

Since PyTorch 2.6, `torch.load` refuses by default to rebuild any Python object outside a short list of safe types,
because rebuilding an arbitrary object can run code hidden in the file. Many OpenMMLab checkpoints contain more than
that list allows: MMEngine's `HistoryBuffer` and `MessageHub`, NumPy arrays and NumPy scalars, saved with the training
state. Such a checkpoint raises `CheckpointGlobalsNotAllowed`, which names the file, what it contains, and the
argument that would load it. To load it:

- `build_split_model(..., allowlist='defaults')` also allows the library's list of what OpenMMLab's released
  checkpoints contain (`cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS`).
- `allowlist=[...]` allows exactly the classes and functions you list; include `'defaults'` in the list to add the
  library's list.
- `trust_checkpoint=True` loads the file with no restriction (`torch.load(weights_only=False)`). Only do this for a
  file you trust completely.

A Split class's `create_from_cfg_and_checkpoint` takes the same arguments.

### MMDetection's `inference_detector` fails on a split model

It fails with `AttributeError: 'PassThroughPreprocessor' object has no attribute 'device'`. A split model does its
preprocessing in `feature_frontend`, so that the frontend can run on a different machine from the backend. Run it
with `feature_frontend` and then `backend`, as in the README's quickstart.

### A segmentation model fails on images given without data samples

Given only images (`feature_frontend({'inputs': images})`), an MMSegmentation model's `backend(..., mode='inference')`
fails with `AttributeError: 'SplitResNetFeatures' object has no attribute 'shape'`. Without data samples,
MMSegmentation takes each image's size from its input tensor, and after the cut that input is the features container.

Data samples are easy to make: one per image, with its size, is enough.

```python
from mmseg.structures import SegDataSample

h, w = image.shape[-2:]
data = {'inputs': [image],
        'data_samples': [SegDataSample(metainfo={'img_shape': (h, w), 'ori_shape': (h, w)})]}
```

`dummy_pipeline` and the model's own test pipeline both make them for you.

### Split pose models predict without flipping the image

MMPose models can average their prediction with the prediction on the horizontally flipped image (`flip_test` in the
model's `test_cfg`). A split pose model turns this off, with a warning: after the cut, the inputs are features, and
flipping the features is not the same as computing the features of the flipped image.

### Some OpenMMLab configs have errors upstream

A few OpenMMLab configs point at the wrong file or at a broken link. The library builds them from corrected files and
warns you that it did. The weights are OpenMMLab's and are checked against their size and sha256. To build them
exactly as OpenMMLab publishes them, pass `upstream_corrections=False`. The configs (by their names on mim):

- `convnext-large_3rdparty_in21k` and `convnext-xlarge_3rdparty_in21k` (MMPretrain): the configs build ConvNeXt-Base.
  Corrected configs ship with this library.
- `vit-small-p16_videomaev2-vit-g-dist-k710-pre_16x4x1_kinetics-400` (MMAction2): the model list points at the
  ViT-Base weights. The ViT-Small weights that the model's README links are downloaded instead.
- A typo in the weights link, so the download fails; the same file is downloaded from the corrected link:
  `convnextv2-tiny_spark-pre_300e_in1k` (MMPretrain), `td-hm_vipnas-mbv3_8xb64-210e_coco-256x192` and
  `rtmo-m_16xb16-700e_crowdpose-640x640` (MMPose), `tpn-tsm_imagenet-pretrained-r50_8xb8-1x1x8-150e_sthv1-rgb`
  (MMAction2), `pspnet_r101-d8_4xb2-80k_cityscapes-769x769` and
  `pspnet_r50-d8-rsb_4xb2-adamw-80k_cityscapes-512x1024` (MMSegmentation). The library cannot split the RTMO model
  yet; the correction lets `resolve_model_files` download its files.

The list is also in `cfm_model_zoo.directory.UPSTREAM_CORRECTIONS`.

### RepPointsV2's weights are converted when the model is first built

The RepPointsV2 model (`MMDetSplitRepPointsV2MaskDetectorSwinT`) uses weights published for an older version of
MMDetection. The first time you build it, the library converts them and saves the converted copy in the cache
directory. It reuses that copy as long as the original file is unchanged. To use a converted
file directly (its name ends in `_converted.pth` or `_converted-<8 hex digits>.pth`):
`build_split_model('MMDetSplitRepPointsV2MaskDetectorSwinT', cut_point=1, source='local',
checkpoint='/path/to/file_converted.pth')`.

### `CertificateVerificationFailed` when downloading

Every download checks the server's TLS certificate. If the check fails, usually because of an outdated list of
certificate authorities or a network proxy that re-signs connections, the library raises
`cfm_model_zoo.directory.CertificateVerificationFailed`, naming the server. To fix it, update the list with
`pip install -U certifi`, or set `REQUESTS_CA_BUNDLE` to your proxy's certificate. `check_certificate=False` skips the
check, at your own risk. Other connection errors are retried.
