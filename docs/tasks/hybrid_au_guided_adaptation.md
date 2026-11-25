# Hybrid AU features for AU-guided adaptation

## Objective

Replace the 12 LibreFace AU intensities used by AU-guided adaptation with a
fixed hybrid vector. Each channel comes from either Py-Feat or OpenGraphAU,
chosen using RAF-DB validation only. Keep the AU loss, attention mechanism,
spatial masks, and the rest of the adaptation recipe unchanged.

The experiment tests whether stronger AU measurements improve the existing
method. It does not add a new loss or change the model architecture.

## Detector selection

The mapping is fixed before training. The validation score is the mean AUROC
for the listed expression classes, computed one class against all other
classes. When the absolute difference between detector scores is below 0.02,
use Py-Feat. Otherwise use the detector with the higher RAF-DB validation
score.

| AU | Expression classes used for selection | Py-Feat AUROC | OpenGraphAU AUROC | Selected detector |
|---|---|---:|---:|---|
| AU1 | fear, surprise, sadness | 0.625 | 0.682 | OpenGraphAU |
| AU2 | fear, surprise | 0.672 | 0.824 | OpenGraphAU |
| AU4 | anger, fear, sadness | 0.646 | 0.701 | OpenGraphAU |
| AU5 | fear, surprise | 0.781 | 0.778 | Py-Feat |
| AU6 | happiness | 0.872 | 0.815 | Py-Feat |
| AU9 | disgust | 0.459 | 0.604 | OpenGraphAU |
| AU12 | happiness | 0.888 | 0.863 | Py-Feat |
| AU15 | sadness | 0.521 | 0.486 | Py-Feat |
| AU17 | sadness | 0.568 | 0.471 | Py-Feat |
| AU20 | fear | 0.673 | 0.466 | Py-Feat |
| AU25 | surprise | 0.584 | 0.580 | Py-Feat |
| AU26 | fear, surprise | 0.729 | 0.822 | OpenGraphAU |

The scores and selection reasons are recorded in
[`raf_hybrid_detector_selection.csv`](../../runs/diagnostics/au-expression-transfer/full-train/raf_hybrid_detector_selection.csv).
Do not change the mapping based on ExpW scores.

AU order remains `(1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)`. The model
continues to receive 12 channels.

## Feature preparation

Both detectors produce probabilities in `[0, 1]`. To put each selected
channel on a source-defined scale, use its RAF-DB train `q01` and `q99` from
[`raf_hybrid_scale_stats.csv`](../../runs/diagnostics/au-expression-transfer/full-train/raf_hybrid_scale_stats.csv):

```text
p_scaled = clip((p - q01) / (q99 - q01), 0, 1)
```

Fit and apply these statistics without RAF-DB validation, RAF-DB test, or
ExpW labels. Fail clearly if a channel has a non-finite statistic or
`q99 <= q01`.

Store one hybrid record per `sample_id`, with 12 values in the fixed AU order
and a 12-element validity vector. A failed detector record invalidates only
the channels selected from that detector. The other detector's selected
channels remain usable. Invalid values are stored as zero and excluded by the
validity vector, never treated as measured zero intensity.

For newly created STR images, run the same selected detector for each channel
and apply the same saved RAF-DB train statistics. If extraction fails, mark
only affected channels invalid. Do not fall back to LibreFace.

## Training integration

- Feed the hybrid vector and per-channel validity into the existing AU
  guidance and AU alignment paths.
- Keep the existing spatial mask construction and its validity checks.
- For attention guidance, zero invalid channels before the existing AU-wise
  product and retain the current division by 12. A source-target pair is
  usable when it has at least one common valid AU channel and valid spatial
  masks.
- In AU alignment, exclude each invalid AU channel from that channel's batch
  weights and effective sample count. Keep the current centroid and loss
  formulas.
- In E4 and E5, shuffle each AU channel independently within the samples where
  that channel is valid, separately for source and target. Keep validity and
  spatial masks fixed, and make the random state resumable as in the current
  shuffled controls.
- Recalculate `q_c` with the existing calibration rule from the calibrated
  original RAF-DB train and unlabeled ExpW train features:

  ```text
  q_c = mean_RAF_train(p_scaled_c) * mean_ExpW_train(p_scaled_c)
  ```

  Invalid channels contribute zero to the corresponding mean. Do not use
  ExpW labels, validation, or test labels to select detectors, fit scales, or
  calculate `q_c`.
- Keep the existing attention mode, `g_scale`, lambda learning rate,
  `tau_mask`, `n_eff_min`, `eta`, optimizer, and training schedule fixed for
  the matched comparison. Record the new `q_c` with the resolved config.

## Experiment protocol

Run the existing E1-E5 ablation matrix with the hybrid features. E0 remains
unchanged because it does not use AU features. Use the same source checkpoint,
manifests, seed, batch size, epoch limit, STR schedule, and checkpoint
selection rule as the corresponding LibreFace runs. The hybrid AU features
and the `q_c` values derived from them are the only intended method inputs
that change.

Use ExpW train as unlabeled adaptation data. Use ExpW validation only for the
existing checkpoint-selection procedure. Do not use ExpW test to make
implementation or hyperparameter choices; evaluate it after the run settings
are frozen.

## Acceptance criteria

1. The hybrid cache has the expected sample IDs, AU order, 12 values, and
   per-channel validity. Its selected values match the source detector caches
   after applying the saved RAF-DB train scale statistics.
2. Missing detector records do not invalidate channels supplied by the other
   detector. STR records use the same mapping and scaling as original train
   records.
3. `q_c` is reproducible from the hybrid cache, uses only original train
   records, and contains 12 finite non-negative values.
4. AU attention and alignment retain their existing formulas and tensor
   dimensions. Invalid channels contribute neither guidance nor alignment
   weight.
5. E1-E5 resolve to the same non-AU settings as their LibreFace counterparts.
   Reports include overall and per-class metrics, AU missingness, valid AU
   counts, and the resolved detector map and `q_c` values.
6. The ExpW test results are produced only after configuration and checkpoint
   selection are frozen.

## Out of scope

- Changing AU-to-expression mappings after inspecting ExpW results.
- Adding AU channels, losses, attention blocks, or a new spatial mask method.
- Retuning the training recipe from ExpW test performance.
- Replacing the image model or changing the E0 baseline.
