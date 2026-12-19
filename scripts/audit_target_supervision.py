"""Audit saved target supervision against ExpW train labels, outside training."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cs_aualign_vit.data.datasets import FaceDataset
from cs_aualign_vit.data.manifests import CLASSES, read_jsonl, sha256, validate_rows, write_json
from cs_aualign_vit.data.transforms import build_transform
from cs_aualign_vit.models import POSTBCSModel, PrototypeBanks
from cs_aualign_vit.training.target_supervision import (
    TargetSupervision,
    refresh_target_supervision,
)


def matrix(truth, prediction, selected):
    size = len(CLASSES)
    return np.bincount(
        truth[selected] * size + prediction[selected], minlength=size * size
    ).reshape(size, size).tolist()


def summarize(supervision, labels):
    truth = np.asarray(labels, dtype=np.int64)
    pseudo = supervision.pseudo_labels.numpy()
    classifier = supervision.predicted_labels.numpy()
    confidence = supervision.confidence.numpy()
    trusted = supervision.trusted_mask.numpy()
    if not (len(truth) == len(pseudo) == len(classifier) == len(confidence) == len(trusted)):
        raise ValueError("Supervision and labels have different lengths")
    if np.any((truth < 0) | (truth >= len(CLASSES))):
        raise ValueError("Invalid true label")
    classes = {}
    for index, name in enumerate(CLASSES):
        predicted = pseudo == index
        actual = truth == index
        used = trusted & predicted
        correct = used & actual
        classes[name] = {
            "true_count": int(actual.sum()),
            "pseudo_label_count": int(predicted.sum()),
            "trusted_count": int(used.sum()),
            "trusted_rate": float(used.sum() / predicted.sum()) if predicted.any() else None,
            "trusted_precision": float(correct.sum() / used.sum()) if used.any() else None,
            "correct_trusted_recall": float(correct.sum() / actual.sum()) if actual.any() else None,
            "confidence_quantiles": np.quantile(confidence[predicted], [0, .25, .5, .75, 1]).tolist() if predicted.any() else None,
        }
    return {
        "epoch": supervision.epoch,
        "samples": len(truth),
        "classes": classes,
        "kmeans_confusion_matrix": matrix(truth, pseudo, np.ones(len(truth), dtype=bool)),
        "classifier_confusion_matrix": matrix(truth, classifier, np.ones(len(truth), dtype=bool)),
        "trusted_pseudo_label_confusion_matrix": matrix(truth, pseudo, trusted),
        "image_kmeans_agree_wrong_count": int(((classifier == pseudo) & (pseudo != truth)).sum()),
        "confidence_bins": [
            {
                "lower": lower,
                "upper": upper,
                "count": int(((confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)).sum()),
                "wrong_agreement_count": int(((confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper) & (classifier == pseudo) & (pseudo != truth)).sum()),
            }
            for lower, upper in ((0, .5), (.5, .7), (.7, .9), (.9, .95), (.95, 1))
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--source-checkpoint", type=Path)
    parser.add_argument("--source-init", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.source_init and args.source_checkpoint is None:
        parser.error("--source-init requires --source-checkpoint")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("class_mapping") != list(CLASSES):
        raise ValueError("Checkpoint class mapping differs from diagnostic classes")
    rows = {row["sample_id"]: row for row in validate_rows(read_jsonl(args.manifest))
            if row["dataset"] == "expw" and row["split"] == "train" and row["usable"]}
    if args.source_init:
        source_state = torch.load(args.source_checkpoint, map_location="cpu", weights_only=True)
        model = POSTBCSModel.from_source_checkpoint(args.source_checkpoint).to(args.device).eval()
        banks = PrototypeBanks.from_source_checkpoint(
            args.source_checkpoint, feature_dim=model.feature_dim
        ).to(args.device).eval()
        dataset = FaceDataset(args.manifest, "target_features", transform=build_transform(
            False, **source_state["preprocessing_config"]
        ))
        ids = [row["sample_id"] for row in dataset.samples]
        supervision = refresh_target_supervision(
            model, banks, DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4),
            ids, epoch=0,
        )
    else:
        ids = state["target_sample_ids"]
        supervision = TargetSupervision.from_state_dict(state["target_supervision"], ids)
    if len(rows) != len(ids) or set(rows) != set(ids):
        raise ValueError("Checkpoint sample IDs differ from usable ExpW train manifest")
    labels = [rows[sid]["label"] for sid in ids]
    report = summarize(supervision, labels)
    report.update(checkpoint=str(args.checkpoint), source_initialization=args.source_init,
                  boundary_completed=state.get("boundary_completed"),
                  manifest=str(args.manifest),
                  manifest_sha256=sha256(args.manifest), classes_order=list(CLASSES))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "report.json", report)
    with (args.output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "true_label", "kmeans_label", "classifier_label", "confidence", "trusted"))
        writer.writerows(zip(ids, labels, supervision.pseudo_labels.tolist(),
                             supervision.predicted_labels.tolist(), supervision.confidence.tolist(),
                             supervision.trusted_mask.tolist(), strict=True))


if __name__ == "__main__":
    main()
