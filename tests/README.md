# The library's tests

These tests check that a split model computes exactly what the unsplit model computes, and that the library's API
behaves as documented. They run on CPU, need no GPU and no dataset, and take about three minutes:

```bash
uv pip install pytest
python -m pytest -q tests                              # from the repository root
CFM_ZOO_NETWORK_TESTS=1 python -m pytest -q tests      # also the two tests that download released weights
```

Run them to check an environment of your own: a different PyTorch, NumPy or transformers version than the ones the
README pins, or a different set of toolboxes.

## Why there are over a thousand

The library's main code splits a backbone's forward pass into a frontend and a backend. For each backbone class, that
code is the class's split mixin. It is correct when the frontend followed by the backend gives exactly the output of
the class's own `forward()`, at every cut point. So most tests are that comparison, repeated for every backbone class,
every cut point and a few input shapes. Each cut takes a different path through the split code: where the frontend
stops, what crosses the cut, and what the backend has to redo. A bug at one cut does not show at the others.

The backbones are built small, with random weights, so these tests check the split code, not the models' accuracy.
[`docs/verified_configs.md`](../docs/verified_configs.md) covers the released models.

## What they cover

Counts as of this version.

| File | Tests | What it checks |
|---|---|---|
| [`test_split_families.py`](test_split_families.py) | 708 | The about 100 backbone classes split since 1.0.0 (MMPretrain, MMPose, MMAction2 and more MMDetection and MMSegmentation classes; the cases are in [`family_cases/`](family_cases/)). For each class: the frontend then the backend equals the unsplit forward, bit for bit, at every cut, at a square and an uneven input size (224×224 and 231×301, unless a class needs its own), and with `out_indices` that skip the first stages (397). The per-image items of a batch resume to each image's own forward (233; not for the temporal-shift video backbones, whose batch items are the frames of one clip). The split mixins hold no state (76). Every verified class has a case, and the backend refuses features of another container type. |
| [`test_split_backbones.py`](test_split_backbones.py) | 222 | The same equivalence check for the ResNet, Swin Transformer and CSP families and the classes that share their forward (196). Which classes the library accepts and which it refuses: an unverified class, or a subclass that overrides `forward`, raises. Also the generated split classes, statelessness, no change to the frontend's feature list, and unpickling in a fresh process. |
| [`test_last_cut.py`](test_last_cut.py) | 26 | At the last cut the frontend hands over the backbone's whole output and the backend runs no backbone. Swin hands over its normed output. A model without a neck refuses the neck cut. |
| [`test_upstream_corrections.py`](test_upstream_corrections.py) | 19 | The corrections to upstream configs and weight links: each is well formed, applied with a warning, and turned off by `upstream_corrections=False`. Also the messages under `source='local'`. |
| [`test_checkpoint_allowlist.py`](test_checkpoint_allowlist.py) | 16 | `allowlist=`: what `None`, `'defaults'` and a list allow; the error a checkpoint gives when it needs more; NumPy checkpoints. |
| [`test_model_wiring.py`](test_model_wiring.py) | 14 | Split MMPretrain classifiers, MMPose top-down estimators and MMAction2 recognizers give exactly the stock model's predictions. A split pose model turns flip test off with a warning. A recognizer refuses the neck cut. |
| [`test_neck_cut.py`](test_neck_cut.py) | 13 | `cut_point=NECK_CUT` on RetinaNet, Swin Mask R-CNN and DDQ-DETR: the predictions equal the full model's, the frontend returns the stock neck outputs, the backend skips the backbone and the neck, and the per-image loss equals the batched one. |
| [`test_defaults.py`](test_defaults.py) | 12 | The defaults (`cut_point=1` in `build_split_model` and the Split classes, `source='mim'`, and the legacy `use_mim=False` still meaning local files), which model types build without the "untested" warning, and the build message: it can be silenced, prints once, and follows a logging setup of your own, its level included. |
| [`test_dummy_pipeline.py`](test_dummy_pipeline.py) | 12 | `dummy_pipeline`: images alone run through a split model of every toolbox (MMDetection, MMSegmentation, MMPretrain, MMPose, 2D and 3D MMAction2 recognizers), also at cut 0; the images pass unchanged with their sizes; paths are read with OpenCV; one image alone is a batch of one; a video recognizer gets a one-frame clip; bad inputs are refused. |
| [`test_packages.py`](test_packages.py) | 11 | The list of supported toolboxes, reading a class name's toolbox, toolboxes that are not installed, and `to_device` on any MMEngine data element. |
| [`test_freeze_stochastic.py`](test_freeze_stochastic.py) | 7 | `freeze_stochastic`: off by default; on, the dropout, drop-path and drop-block layers stay in eval mode through every `.train()` call and nothing else changes, torch's attention dropout is turned off, a Swin frontend in training mode gives the same features twice, and a training frontend still applies the preprocessor's batch augments. |
| [`test_register_split_backbone.py`](test_register_split_backbone.py) | 9 | `register_split_backbone`: a backbone of the user's own, split through the driver, is refused before and splits bit-exact at every cut after (also with `out_indices` that skip the first stage), also through the split model's frontend and backend; its subclasses are accepted; registering again is idempotent; a different mixin is refused, also for a class already split through the `forward()` it inherits (mmdet's `ResNeXt`); bad arguments raise. |
| [`test_split_features.py`](test_split_features.py) | 7 | The feature containers: iteration per image, never changing the container, slicing the state that crosses a cut. |
| [`test_split_load.py`](test_split_load.py) | 3 | Loading a checkpoint into a split backbone equals loading it into the stock one, including old-format Swin checkpoints. |
| [`test_released_weights.py`](test_released_weights.py) | 2 | Real released weights (MMPretrain ResNet-18, MMPose HRNet-W32): the split model equals the stock one. Runs only with `CFM_ZOO_NETWORK_TESTS=1`, since it downloads them. |

## Expected skips

A few tests run only in some environments, and skip elsewhere:

- **`downloads released checkpoints`:** the two tests on released weights run only with `CFM_ZOO_NETWORK_TESTS=1`.
- **`<toolbox> is installed`:** the tests of what happens without a toolbox run only when it is missing.
- **`<toolbox> is not installed`:** a toolbox's cases run only when it is installed.

`python -m pytest -q -rs tests` lists them.
