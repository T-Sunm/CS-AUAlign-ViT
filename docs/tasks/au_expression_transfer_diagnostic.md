# AU-expression transfer diagnostic

## Question

This diagnostic asks whether the relation from 12 LibreFace AU intensities to
the seven expression classes transfers from RAF-DB to ExpW, and whether AU
probabilities add information to a source-only image classifier. It is an
analysis experiment, not part of UDA training.

## Inputs

- RAF-DB official train/test and ExpW train manifests.
- LibreFace caches keyed by `sample_id`, with AU order
  `(1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)`.
- `runs/source-pretraining-val/best.pt`, trained only from RAF-DB.
- Image probability CSVs for RAF-DB train/test and ExpW train, exported from
  that same source-only checkpoint.

`scripts/export_adaptation_probabilities.py` records checkpoint kind, SHA-256,
domain, split, branch and prototype bank beside every probability CSV. The
diagnostic rejects missing or mismatched metadata. ExpW test is excluded.

## Selection and evaluation

The source checkpoint's `training_config` is authoritative for the RAF-DB
validation ratio and seed. The diagnostic reconstructs exactly the 10% split
used during source pretraining. On that subset it selects logistic-regression
regularization `C` and the late-fusion AU weight `alpha`.

After selection, the AU model is refit on all valid RAF-DB official-train
samples. RAF-DB official test and ExpW train are final evaluation sets and do
not select parameters. The source image checkpoint was itself selected on the
same RAF validation subset, so the validation fusion score is calibration
evidence; the independent results are RAF official test and ExpW train.

The two ExpW normalization conditions are:

1. `source_statistics`: RAF-DB train mean/std transforms both domains.
2. `per_domain_statistics`: ExpW train uses its own unlabeled mean/std.

The AU-only model is balanced multinomial logistic regression. Fusion is:

```text
p_fusion = (1 - alpha) * p_image + alpha * p_AU
```

Image-only, AU-only and image+AU are scored on the same complete cases. The
report also records, by true class, `image_wrong_au_right` and
`image_right_au_wrong`. Domain drop is RAF-DB official-test metric minus ExpW
train metric for accuracy, balanced accuracy, macro F1 and weighted F1.

## Artifacts

`scripts/audit_au_expression_transfer.py` writes:

- `resolved_config.json`: all input paths/SHA-256 identities and fixed grids;
- `report.json`: missingness, selected parameters, RAF test/ExpW metrics,
  class-level complementary errors and domain drops;
- `predictions.csv`: RAF test and ExpW probabilities for later paired analysis.

Any paper text must call the ExpW result a train-set diagnostic. The comparison
uses a source-only image checkpoint, so it measures cross-domain degradation
without adaptation effects from E0 or E3.

## Commands

Create the missing RAF-DB official-test AU cache once:

```bash
./.venv-au/bin/python scripts/extract_au_cache.py \
  --manifest data/processed/raf-v5-deduplicated/processed.jsonl \
  --output runs/au_cache/raf_db_test.csv \
  --split test \
  --device cuda:0
```

Export source-only image probabilities for the three required sets:

```bash
uv run --python 3.12 python scripts/export_adaptation_probabilities.py \
  --manifest data/processed/raf-v5-deduplicated/processed.jsonl \
  --checkpoint runs/source-pretraining-val/best.pt \
  --checkpoint-kind source --domain source --split train --device cuda:0 \
  --output runs/diagnostics/au-expression-transfer/source_raf_train.csv

uv run --python 3.12 python scripts/export_adaptation_probabilities.py \
  --manifest data/processed/raf-v5-deduplicated/processed.jsonl \
  --checkpoint runs/source-pretraining-val/best.pt \
  --checkpoint-kind source --domain source --split test --device cuda:0 \
  --output runs/diagnostics/au-expression-transfer/source_raf_test.csv

uv run --python 3.12 python scripts/export_adaptation_probabilities.py \
  --manifest /home/minhvduc/FER-DomainAdaptation/CS-AUAlign-ViT/data/processed/expw-v1/processed.jsonl \
  --checkpoint runs/source-pretraining-val/best.pt \
  --checkpoint-kind source --domain target --split train --device cuda:0 \
  --output runs/diagnostics/au-expression-transfer/source_expw_train.csv
```

Run the diagnostic:

```bash
uv run --python 3.12 python scripts/audit_au_expression_transfer.py \
  --au-format libreface \
  --source-manifest data/processed/raf-v5-deduplicated/processed.jsonl \
  --target-manifest /home/minhvduc/FER-DomainAdaptation/CS-AUAlign-ViT/data/processed/expw-v1/processed.jsonl \
  --source-checkpoint runs/source-pretraining-val/best.pt \
  --source-au-cache runs/au_cache/raf_db_train.csv \
  --source-test-au-cache runs/au_cache/raf_db_test.csv \
  --target-au-cache runs/au_cache/expw_train.csv \
  --source-image-predictions runs/diagnostics/au-expression-transfer/source_raf_train.csv \
  --source-test-image-predictions runs/diagnostics/au-expression-transfer/source_raf_test.csv \
  --target-image-predictions runs/diagnostics/au-expression-transfer/source_expw_train.csv \
  --output runs/diagnostics/au-expression-transfer/source-only-seed42
```
