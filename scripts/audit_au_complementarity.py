"""Compare existing RAF-trained AU predictions with image and k-means errors."""

import argparse
import csv
import json
import math
from pathlib import Path

from cs_aualign_vit.data.manifests import CLASSES, read_jsonl, sha256, write_json


def rows(path, *, au_target=False):
    with path.open(newline="") as stream:
        result = {}
        for row in csv.DictReader(stream):
            if au_target and (row["evaluation"], row["normalization"]) != ("expw_train", "source_statistics"):
                continue
            sid = row["sample_id"]
            if not sid or sid in result:
                raise ValueError(f"Duplicate or empty sample ID in {path}: {sid}")
            result[sid] = row
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--au-predictions", required=True, type=Path,
                        help="predictions.csv from audit_au_expression_transfer.py")
    parser.add_argument("--au-resolved-config", required=True, type=Path)
    parser.add_argument("--image-probabilities", required=True, type=Path)
    parser.add_argument("--supervision-predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".json":
        parser.error("--output must end in .json")
    au_config = json.loads(args.au_resolved_config.read_text())
    if au_config.get("au_format") != "hybrid":
        raise ValueError("AU correction diagnostic requires a hybrid AU predictor")
    if au_config.get("inputs", {}).get("target_manifest", {}).get("sha256") != sha256(args.manifest):
        raise ValueError("AU predictions use a different target manifest")
    metadata = json.loads(args.image_probabilities.with_suffix(".metadata.json").read_text())
    if (metadata.get("domain"), metadata.get("split"), metadata.get("branch")) != ("target", "train", "target"):
        raise ValueError("Image probabilities must be from ExpW target train")
    if metadata.get("checkpoint_kind") not in {"source", "adaptation"}:
        raise ValueError("Unknown image checkpoint kind")
    if metadata.get("manifest", {}).get("sha256") != sha256(args.manifest):
        raise ValueError("Image probabilities use a different manifest")
    manifest = {row["sample_id"]: row for row in read_jsonl(args.manifest)
                if row["dataset"] == "expw" and row["split"] == "train" and row["usable"]}
    au = rows(args.au_predictions, au_target=True)
    image = rows(args.image_probabilities)
    supervision = rows(args.supervision_predictions)
    if set(supervision) != set(manifest) or set(image) != set(manifest):
        raise ValueError("Image or supervision predictions do not cover ExpW train")
    if not au or not set(au).issubset(manifest):
        raise ValueError("AU predictions have no matching ExpW train samples")
    bins = ((0, .5), (.5, .7), (.7, .9), (.9, .95), (.95, 1.0))
    report = {}
    cases = []
    for class_index, class_name in enumerate(CLASSES):
        report[class_name] = {}
        for lower, upper in bins:
            report[class_name][f"{lower:.2f}-{upper:.2f}"] = {
                "both_correct": 0, "image_only_correct": 0,
                "au_only_correct": 0, "both_wrong": 0,
                "image_kmeans_agree_wrong": 0,
            }
    covered = 0
    for sid, row in manifest.items():
        if sid not in au:
            continue  # AU extraction failed: complete-case analysis only.
        au_row = au[sid]
        image_values = [float(image[sid][f"prob_{name}"]) for name in CLASSES]
        if (any(not math.isfinite(value) or value < 0 for value in image_values)
                or not math.isclose(sum(image_values), 1.0, abs_tol=1e-4)):
            raise ValueError(f"Invalid image probabilities for {sid}")
        image_label = max(range(len(CLASSES)), key=image_values.__getitem__)
        confidence = image_values[image_label]
        au_label = int(au_row["au_prediction"])
        if au_label not in range(len(CLASSES)):
            raise ValueError(f"Invalid AU prediction for {sid}")
        truth = row["label"]
        if int(au_row["label"]) != truth or int(supervision[sid]["true_label"]) != truth:
            raise ValueError(f"Label mismatch for {sid}")
        group = ("both_correct" if image_label == truth and au_label == truth else
                 "image_only_correct" if image_label == truth else
                 "au_only_correct" if au_label == truth else "both_wrong")
        for lower, upper in bins:
            if lower <= confidence < upper or (upper == 1 and confidence == 1):
                counts = report[CLASSES[truth]][f"{lower:.2f}-{upper:.2f}"]
                counts[group] += 1
                if image_label == int(supervision[sid]["kmeans_label"]) != truth:
                    counts["image_kmeans_agree_wrong"] += 1
                cases.append((sid, CLASSES[truth], CLASSES[image_label],
                              CLASSES[au_label], CLASSES[int(supervision[sid]["kmeans_label"])],
                              confidence, group, image_label == int(supervision[sid]["kmeans_label"]) != truth))
                covered += 1
                break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not covered:
        raise ValueError("No complete AU and image cases")
    write_json(args.output, {
        "manifest": str(args.manifest), "complete_cases": covered,
        "confidence_source": "image classifier maximum probability",
        "normalization": "source_statistics", "by_class_and_confidence": report,
    })
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "true_label", "image_prediction", "au_prediction",
                         "kmeans_prediction", "image_confidence", "group",
                         "image_kmeans_agree_wrong"))
        writer.writerows(cases)


if __name__ == "__main__":
    main()
