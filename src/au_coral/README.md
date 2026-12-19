# AU–CORAL baseline

Implementation of `docs/tasks/baseline_cd_fer_au_coral.md`. All implementation
code lives in this package. Local modules own manifest reading, transforms,
hybrid AU caches, source checkpoint loading, splitting and metrics. There are
no imports from the other baseline. Existing manifests, caches and source
checkpoint files remain compatible inputs; sharing their formats does not
require sharing Python modules.

```text
au_coral/
├── __main__.py           # python -m au_coral
├── cli.py                # Arguments and run orchestration
├── data/
│   ├── manifests.py      # Class order and artifact hashes
│   ├── datasets.py       # Source/target image loading
│   ├── transforms.py     # Preprocessing and worker seeds
│   ├── splits.py         # Source validation split
│   ├── stream.py         # Replayable batches and augmentation
│   ├── au_cache.py       # Hybrid detector cache
│   └── cached_faces.py   # Images with AU scores
├── models/
│   ├── source.py         # Swin and prototype head
│   └── au_coral.py       # AU attention and fusion
├── training/
│   ├── checkpoints.py   # Source checkpoint loading
│   ├── config.py        # YAML recipe and CLI overrides
│   ├── contracts.py     # Matched-run consistency checks
│   ├── output.py        # Run naming and restart
│   ├── state.py         # RNG snapshots and atomic saves
│   ├── engine.py        # Training and evaluation
│   ├── losses.py        # CORAL and shuffle control
│   └── metrics.py       # Classification metrics
└── analysis/
    ├── __main__.py      # python -m au_coral.analysis
    └── paired.py        # Transitions, heatmaps and margins
```

Tests for this baseline live in `tests/au_coral/`. Modules import only this
package and external libraries; the other baseline has no role in this tree.

From the repository root, use `PYTHONPATH=src uv run python -m au_coral --help`.
The explicit `PYTHONPATH` also makes this sibling package available before
changing or reinstalling the existing project distribution.

Training requires `--run A|B|C|D`, `--source-manifest` and `--target-manifest`.
Output defaults to `runs/au-coral/a-seed42-YYYYMMDD-HHMMSS`, etc., using Vietnam time.
New runs receive new timestamps. Resume/restart identify an existing directory
using `--output`; an explicit checkpoint path also determines the resume directory.
`run_identity.json` records the folder ID and number of explicit restarts. Architecture controls
receive descriptive names; restarting never adds a suffix. Use `--output` only
when deliberately choosing a different experiment directory.
The recipe defaults to `configs/training/au_coral.yaml`; select
another file with `--config`. Its `training` section contains steps, batch size,
learning rate, momentum, weight decay, validation interval, workers, seed and
device. The `loss` section contains `lambda_align`. Explicit CLI options override
the corresponding YAML values. Each run saves `resolved_config.yaml` and the
input/checkpoint contract in `resolved_config.json`.

The initial YAML uses batch size **64 per domain**, 1,000 steps and lambda 1.
Steps and lambda are pilot starting values, not calibrated settings. Lock one
recipe before the matched A/B/C/D comparison. M0 uses the YAML batch size;
A-D evaluation uses the saved training recipe, with device/workers configurable.

```bash
PYTHONPATH=src uv run python scripts/train_au_coral.py --run A \
  --config configs/training/au_coral.yaml \
  --source-manifest SOURCE_MANIFEST --target-manifest TARGET_MANIFEST
```

Replace the manifest placeholders with the verified input paths. B/C/D use the
same config; C/D also require the AU inputs described below.
The source checkpoint defaults to `runs/source-pretraining-val/best.pt`.
Training uses FP32, SGD (default momentum 0.9 and weight decay 0.001), cosine LR,
seed 42, fixed BN statistics, and source-validation Macro-F1 selection.
All four runs consume the same source/target batch streams. A/C do not use
target features in their objective. Source validation IDs are reconstructed
from the original checkpoint and excluded from training.

C/D additionally require `--source-au-cache` and `--target-au-cache`.
The trainer reads each cache's existing `.json` sidecar and checks the AU order,
detector selection and source scaling match across domains. Cache and metadata
hashes are saved in the run contract. No separate provenance file is needed.
Training caches remain immutable. C/D evaluation can supply a separate
`--evaluation-au-cache PATH.csv` with its `.json` sidecar. The existing
`--source-au-cache` and `--target-au-cache` still identify the original training
inputs and must match checkpoint hashes. The evaluation cache must use identical
AU order, detector selection and source scaling. Its hashes are recorded separately.
Every test ID must have a record; detector failures may have all validity flags
zero and are reported separately from absent records.

Use `evaluate --run M0` for the original source model. A-D evaluation additionally
requires `--checkpoint RUN/best.pt`. Supply the same inputs and architecture
flags as training. Evaluation exports Macro-F1, Accuracy, per-class metrics,
IDs, logits, g/z, AU scores/validity, and attention for the first 64 manifest IDs.
The evaluator requires 30,370 usable test samples. Input hashes identify the
actual split; sample count alone does not establish its provenance.

Controls: `--shuffle-train` for D, `--shuffle-eval` for inference only,
`--pooling uniform|direct`, and `--freeze-head`. Evaluating a shuffle-trained D
still requires `--shuffle-train` to identify its architecture contract; it uses
true scores unless `--shuffle-eval` is also provided. Whole vectors are shuffled
within equal validity masks. Report changed and eligible counts.

`best.pt` is the selected evaluation checkpoint. `last.pt` is a versioned resume
checkpoint saved at validation boundaries and the final step. It contains model,
optimizer, scheduler, Python/NumPy/Torch/CUDA RNG, shuffle RNG, validation-loader
RNG, consumed source/target batch cursors, and the best model/step so far.
Keeping the best model in `last.pt` also repairs `best.pt` if interrupted between
the two file writes. Checkpoints from before schema version 2 cannot resume.

Use `--output RUN --resume` with the original inputs and recipe to continue
that run's `last.pt`. Alternatively, `--resume RUN/last.pt` infers the output
directory from the checkpoint. A new run omits both flags and prints its
timestamped directory. A-D start independently from the same source checkpoint.
Use `--restart` to train from step zero in the same directory: it explicitly
deletes the previous training checkpoints and logs after validating inputs and
the matched recipe. Resume and restart are mutually exclusive. Without either
flag, a nonempty run directory is rejected. A missing resume checkpoint is an
error, never an automatic restart. No existing artifacts are deleted merely by
adding this implementation; deletion happens only when the user runs `--restart`.
Resume refuses changes to batch size, steps, LR schedule, workers/device, split,
preprocessing, architecture or input hashes. It discards only log entries after
the committed checkpoint and continues from the next batch. Recovery does not
extend the training horizon. The source and target streams cycle independently;
per-sample augmentation is seeded by domain, cycle and sample index so worker
prefetch cannot change resumed samples. This data policy is versioned in the
run contract; older runs need a fresh matched comparison.

Run A-D independently with the same YAML, source checkpoint and manifests.
Each run records its recipe, input hashes and split identity for comparison.
`--reference-run` is optional if an explicit cross-run consistency check is
desired; it never loads weights from that run. New output directories must be empty.

Use the repository-style entry points:

```bash
PYTHONPATH=src uv run python scripts/train_au_coral.py --help
PYTHONPATH=src uv run python scripts/evaluate_au_coral.py --help
PYTHONPATH=src uv run python scripts/compare_au_coral.py --help
```

`metrics.jsonl` records step, source/target samples consumed, ordered batch-ID hashes, LR used,
next LR, losses, gradient norms and validation metrics. `summary.json` records
completed/selected steps and the selected source Macro-F1. Input hashes and
resolved configuration remain in the run metadata. A/C consume the target stream
for matched data scheduling; its samples-seen counter does not imply target loss.

The old source checkpoint does not record its manifest hash; verify the source
manifest against its original training data before interpreting results.

The user reported 17 tests passing before the later logging/naming changes.
Those later changes have not been executed here. To check the current code:
`PYTHONPATH=src uv run python -m pytest tests/au_coral/ -q`.

Paired analysis: `PYTHONPATH=src uv run python -m au_coral.analysis BEFORE AFTER OUTPUT`.
This produces count/rate heatmaps, delta Macro-F1/Accuracy, and pairwise margins.
Margin movement alone does not isolate embedding changes unless the compared
heads are identical. Attention exports are available for inspecting the fixed subset;
select corrected, harmed and kept-correct images by their exported IDs.
