# Changelog

## 1.1.0 (2026-12-08)

**Changed defaults:**

- **Split models split after the first backbone stage by default** (`cut_point=1`, in `build_split_model` and in
  the Split classes' constructors; it was 0).
  `cut_point=0` does not split the network: the frontend only preprocesses, and hands over the preprocessed image
  tensor rather than a features container.
- **Models download by default:** `source='mim'` is the default of `build_split_model` and `resolve_model_files`
  (it was `'local'`). Pass `source='local'` to use only files already on disk; the legacy `use_mim=False` still means
  that. Under the default the cache must be writable, also when you pass `checkpoint=`, since the config still
  downloads into it.

**Added:**

- `dummy_pipeline(model, images)` (`cfm_model_zoo.split_utils`): the smallest batch a split model of any toolbox runs
  on, from image files, arrays or tensors alone, with no resizing; the quickstart uses it instead of an OpenMMLab
  test pipeline. It shows that a model runs; for accurate predictions, use the model's own test pipeline.
- `freeze_stochastic`: set `model.freeze_stochastic = True` and the model's dropout, drop-path and drop-block layers
  stay in eval mode through every `.train()` call, and so does torch's `MultiheadAttention` (its attention dropout).
  The data preprocessor's batch augmentations still apply in training mode. The docstring of
  `split_utils.freeze_stochastic_layers` lists what it covers and what it does not.
- `register_split_backbone(backbone_cls, mixin)` (`cfm_model_zoo.split_backbones`): splits a backbone of your own,
  with a split mixin you write, usually on the stage-loop driver `StageLoopSplitMixin`. A class the library already
  splits, also through a `forward()` it inherits, cannot be registered with another mixin.

**Fixed:**

- The `detection` extra excludes transformers 5.19.0, with which `import cfm_model_zoo` fails on a machine with
  no GPU under PyTorch 2.6 (it calls `torch.accelerator.current_accelerator()` at import, which raises there).
- `scripts/build_mm_libs.sh` no longer empties pip's cache (`pip cache purge`), and builds MMCV in a new temporary
  folder each run, so a failed run no longer stops the next one.
- A missing toolbox's error names the extra to install, without suggesting a PyPI install (the package is not on
  PyPI).
- The container image runs as your own user (the README's `docker run --user ...`), so the weights it downloads into
  the mounted cache are yours, not root's; the repository in the image stays usable with `git` as that user.
- 36 model types that `docs/verified_configs.md` lists as verified (TOOD, CenterNet, RTMDet, YOLOX and others) no
  longer build with a warning that calls them untested.

**Changed:** `build_split_model`'s "Building model of type ..." message is logged (the `cfm_model_zoo` logger) instead
of printed. Until you set up logging it shows on stderr; once you do, your setup's level applies to it (for example,
`logging.basicConfig(level=logging.WARNING)` hides it). `logging.getLogger('cfm_model_zoo').setLevel(logging.WARNING)`
silences it either way.

**Documentation:** a shorter README; [docs/known_issues.md](docs/known_issues.md) for installation and usage quirks,
including what we found with newer PyTorch and Python versions; this changelog. The models page
([cfm_model_zoo/configs/README.md](cfm_model_zoo/configs/README.md)) now also cites MMPretrain, MMPose and MMAction2.

## 1.0.0 (2026-12-01)

- **Three more toolboxes:** MMPretrain image classifiers, MMPose top-down pose estimators and MMAction2 recognizers
  split, on about 100 more backbone classes (ConvNets, vision transformers, HRNet, video backbones), each checked
  bit-exact against its own forward at every cut.
- **The neck cut:** `cut_point=NECK_CUT` splits after the neck, so the frontend runs the whole backbone and the neck.
  A model without a neck refuses it, since its neck cut would be the last backbone cut.
- **Upstream errors corrected:** a few zoo configs whose upstream config or weights link is wrong build corrected,
  with a warning (`upstream_corrections=False` turns this off).
- **Checkpoint loading:** `build_split_model(..., allowlist=...)` says what a checkpoint may contain beyond torch's own
  safe list.
- **Feature containers:** `SplitStageFeatures` (the backbones added in 1.0.0), `SplitBackboneFeatures` (the last cut)
  and `SplitNeckFeatures` (the neck cut). All five containers share one base class, `SplitFeatures`.

**Breaking changes** from 0.1.x:

- **Checkpoints load with torch's own safe list only, unless you pass `allowlist`:** `build_split_model` has a new
  argument, `allowlist`, whose default `None` allows nothing beyond torch's own `weights_only` list. 0.1.x had no such
  argument and always loaded checkpoints with the library's list (`cfm_model_zoo.TORCH_LOAD_SAFE_GLOBALS`), so some
  OpenMMLab checkpoints that loaded under 0.1.x now raise `CheckpointGlobalsNotAllowed`, whose message says so; pass
  `allowlist='defaults'` for the 0.1.x behaviour.
- **The last cut** (`cut_point` = the number of backbone stages) now hands over the backbone's own, complete
  `forward()` output, post-processing included, in `SplitBackboneFeatures`; the backend runs no backbone. Predictions
  are unchanged, but the tensors at that cut can differ from 0.1.x's (for a Swin backbone they are now normalised).

The verification table of 0.1.1 is kept as [docs/verified_configs_0.1.1.md](docs/verified_configs_0.1.1.md).

## 0.1.1 (2026-10-21)

- The library imports under NumPy 1.x, and loads checkpoints saved under NumPy 2.
- The container image, `ghcr.io/picagrad/cfm-model-zoo:0.1.1-cu124`.
- Two installs: the exact verified versions (`constraints-pinned.txt`) and a flexible set (`constraints.txt`).

## 0.1.0 (2026-10-12)

First public release: split MMDetection and MMSegmentation models on ResNet and Swin Transformer backbones.
