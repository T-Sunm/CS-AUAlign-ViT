"""Diagnose whether AU-expression relations transfer to ExpW train.

The script trains on RAF-DB labels, selects every hyperparameter on a grouped
RAF-DB validation fold, and uses ExpW train labels only for final diagnostics.
Hybrid AU caches are the default; the historical LibreFace format is explicit.
Image prediction CSVs must contain ``sample_id`` plus one ``prob_<class>``
column for every class in ``CLASSES``.
"""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from cs_aualign_vit.data.au_guidance import AU_COLUMNS, AU_VALID_COLUMNS
from cs_aualign_vit.data.manifests import CLASSES, read_jsonl, validate_rows, write_json
from cs_aualign_vit.training.evaluation import metrics_from_confusion
from cs_aualign_vit.training.source_pretraining import (
    CHECKPOINT_VERSION,
    stratified_split_indices,
)


CS = (0.01, 0.1, 1.0, 10.0)
AU_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
PROBABILITY_COLUMNS = tuple(f"prob_{name}" for name in CLASSES)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--au-format", choices=("hybrid", "libreface"), default="hybrid")
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--target-manifest", required=True, type=Path)
    parser.add_argument("--source-checkpoint", required=True, type=Path)
    parser.add_argument("--source-au-cache", required=True, type=Path)
    parser.add_argument("--source-test-au-cache", required=True, type=Path)
    parser.add_argument("--target-au-cache", required=True, type=Path)
    parser.add_argument("--source-image-predictions", required=True, type=Path)
    parser.add_argument("--source-test-image-predictions", required=True, type=Path)
    parser.add_argument("--target-image-predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_rows(path, dataset, split):
    rows = [
        row
        for row in validate_rows(read_jsonl(path))
        if row["usable"] and row["split"] == split
    ]
    if not rows or any(row["dataset"] != dataset for row in rows):
        raise ValueError(f"Expected non-empty {dataset} {split} manifest: {path}")
    return rows


def read_au_cache(path, au_format="hybrid"):
    records = {}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = ({"sample_id", *AU_COLUMNS, *AU_VALID_COLUMNS}
                    if au_format == "hybrid" else {"sample_id", "status", *AU_COLUMNS})
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"AU cache is missing columns: {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            sample_id = row["sample_id"]
            if not sample_id or sample_id in records:
                raise ValueError(f"Invalid or duplicate AU sample_id at line {line}")
            if au_format == "hybrid":
                validity = [row[column] for column in AU_VALID_COLUMNS]
                if any(value not in {"0", "1"} for value in validity):
                    raise ValueError(f"Invalid hybrid AU validity at line {line}")
                if "0" in validity:
                    records[sample_id] = None
                    continue
            else:
                if row["status"] == "failed":
                    records[sample_id] = None
                    continue
                if row["status"] != "success":
                    raise ValueError(f"Invalid AU status at line {line}: {row['status']!r}")
            try:
                values = np.asarray([float(row[column]) for column in AU_COLUMNS])
            except ValueError as error:
                raise ValueError(f"Non-numeric AU value at line {line}") from error
            if au_format == "libreface":
                values = values / 5.0
            if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError(f"Normalized AU intensity outside [0, 1] at line {line}")
            records[sample_id] = values
    return records


def validate_hybrid_cache_provenance(paths):
    reference = None
    for path in paths:
        metadata = json.loads(Path(path).with_suffix(".json").read_text())
        identity = (metadata.get("au_order"), metadata.get("selection"), metadata.get("scales"))
        if not all(identity):
            raise ValueError(f"Incomplete hybrid AU metadata: {path}")
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError("Hybrid AU caches use different detector selections or scales")


def read_image_predictions(path):
    records = {}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", *PROBABILITY_COLUMNS}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Image predictions are missing columns: {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            sample_id = row["sample_id"]
            if not sample_id or sample_id in records:
                raise ValueError(f"Invalid or duplicate prediction sample_id at line {line}")
            try:
                probabilities = np.asarray(
                    [float(row[column]) for column in PROBABILITY_COLUMNS], dtype=np.float64
                )
            except ValueError as error:
                raise ValueError(f"Non-numeric image probability at line {line}") from error
            if (
                not np.isfinite(probabilities).all()
                or (probabilities < 0).any()
                or not np.isclose(probabilities.sum(), 1.0, atol=1e-4)
            ):
                raise ValueError(f"Invalid image probabilities at line {line}")
            records[sample_id] = probabilities / probabilities.sum()
    return records


def validate_prediction_metadata(path, checkpoint, domain, split):
    metadata_path = Path(path).with_suffix(".metadata.json")
    try:
        metadata = json.loads(metadata_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid image prediction metadata: {metadata_path}") from error
    expected = {
        "checkpoint_kind": "source",
        "domain": domain,
        "split": split,
        "branch": domain,
        "prototype_bank": domain,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Image prediction metadata {key} must be {value!r}")
    if metadata.get("checkpoint", {}).get("sha256") != sha256(checkpoint):
        raise ValueError("Image predictions use a different source checkpoint")


def missing_report(rows, au):
    by_class = {}
    for label, name in enumerate(CLASSES):
        selected = [row for row in rows if row["label"] == label]
        missing = sum(au.get(row["sample_id"]) is None for row in selected)
        by_class[name] = {
            "total": len(selected),
            "missing": missing,
            "missing_rate": missing / len(selected) if selected else None,
        }
    missing = sum(au.get(row["sample_id"]) is None for row in rows)
    return {
        "total": len(rows),
        "missing": missing,
        "missing_rate": missing / len(rows),
        "by_class": by_class,
    }


def complete_cases(rows, au, image):
    selected = [
        row
        for row in rows
        if au.get(row["sample_id"]) is not None and row["sample_id"] in image
    ]
    if not selected:
        raise ValueError("No samples have both valid AU and image predictions")
    return {
        "rows": selected,
        "x": np.stack([au[row["sample_id"]] for row in selected]),
        "image": np.stack([image[row["sample_id"]] for row in selected]),
        "y": np.asarray([row["label"] for row in selected]),
        "groups": np.asarray([row["group_id"] for row in selected]),
    }


def standardize(values, mean, scale):
    return (values - mean) / scale


def statistics(values):
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return mean, scale


def metric(y, probabilities):
    matrix = confusion_matrix(y, probabilities.argmax(axis=1), labels=range(len(CLASSES)))
    return metrics_from_confusion(matrix)


def metric_key(result):
    return result["macro_f1"], result["balanced_accuracy"], result["accuracy"]


def fit_au_model(x, y, c, seed):
    return LogisticRegression(
        C=c,
        class_weight="balanced",
        max_iter=2000,
        random_state=seed,
    ).fit(x, y)


def train_au_model(x_train, y_train, x_validation, y_validation, seed):
    candidates = []
    for c in CS:
        model = fit_au_model(x_train, y_train, c, seed)
        validation_result = metric(y_validation, model.predict_proba(x_validation))
        candidates.append((metric_key(validation_result), c, model))
    _, c, model = max(candidates, key=lambda item: (item[0], -item[1]))
    return c, model


def choose_au_weight(y, image_probabilities, au_probabilities):
    candidates = []
    for weight in AU_WEIGHTS:
        fused = (1.0 - weight) * image_probabilities + weight * au_probabilities
        candidates.append((metric_key(metric(y, fused)), weight))
    return max(candidates, key=lambda item: (item[0], -item[1]))[1]


def complementary_errors(y, image_probabilities, au_probabilities):
    image_correct = image_probabilities.argmax(axis=1) == y
    au_correct = au_probabilities.argmax(axis=1) == y
    result = {}
    for label, name in enumerate(CLASSES):
        selected = y == label
        total = int(selected.sum())
        image_wrong_au_right = int((selected & ~image_correct & au_correct).sum())
        image_right_au_wrong = int((selected & image_correct & ~au_correct).sum())
        result[name] = {
            "samples": total,
            "image_wrong_au_right": image_wrong_au_right,
            "image_wrong_au_right_rate": image_wrong_au_right / total if total else None,
            "image_right_au_wrong": image_right_au_wrong,
            "image_right_au_wrong_rate": image_right_au_wrong / total if total else None,
        }
    return result


def evaluation_block(y, image_probabilities, au_probabilities, au_weight):
    fusion_probabilities = (
        (1 - au_weight) * image_probabilities + au_weight * au_probabilities
    )
    return {
        "image_only": metric(y, image_probabilities),
        "au_only": metric(y, au_probabilities),
        "image_plus_au": metric(y, fusion_probabilities),
        "complementary_errors_by_class": complementary_errors(
            y, image_probabilities, au_probabilities
        ),
    }, fusion_probabilities


def metric_drop(source_result, target_result):
    names = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")
    return {
        model: {
            name: source_result[model][name] - target_result[model][name]
            for name in names
        }
        for model in ("image_only", "au_only", "image_plus_au")
    }


def source_validation_ids(rows, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("schema_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported source checkpoint schema")
    training = state.get("training_config")
    if not isinstance(training, dict):
        raise ValueError("Source checkpoint is missing training configuration")
    ratio, seed = training.get("validation_ratio"), training.get("seed")
    if not isinstance(seed, int) or not isinstance(ratio, (int, float)):
        raise ValueError("Source checkpoint has an invalid validation split configuration")
    train_indices, validation_indices = stratified_split_indices(rows, ratio, seed)
    return (
        {rows[index]["sample_id"] for index in train_indices},
        {rows[index]["sample_id"] for index in validation_indices},
        float(ratio),
        seed,
    )


def write_predictions(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields = [
        "evaluation",
        "normalization",
        "sample_id",
        "label",
        "class_name",
        "image_prediction",
        "au_prediction",
        "fusion_prediction",
        *[f"au_{column}" for column in PROBABILITY_COLUMNS],
        *[f"fusion_{column}" for column in PROBABILITY_COLUMNS],
    ]
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def prediction_rows(evaluation, normalization, data, au_probabilities, fusion_probabilities):
    rows = []
    for row, image_p, au_p, fusion_p in zip(
        data["rows"],
        data["image"],
        au_probabilities,
        fusion_probabilities,
        strict=True,
    ):
        output = {
            "evaluation": evaluation,
            "normalization": normalization,
            "sample_id": row["sample_id"],
            "label": row["label"],
            "class_name": row["class_name"],
            "image_prediction": int(image_p.argmax()),
            "au_prediction": int(au_p.argmax()),
            "fusion_prediction": int(fusion_p.argmax()),
        }
        output.update(
            {
                f"au_{column}": value
                for column, value in zip(PROBABILITY_COLUMNS, au_p, strict=True)
            }
        )
        output.update(
            {
                f"fusion_{column}": value
                for column, value in zip(PROBABILITY_COLUMNS, fusion_p, strict=True)
            }
        )
        rows.append(output)
    return rows


def run(args):
    source_rows = manifest_rows(args.source_manifest, "raf_db", "train")
    source_test_rows = manifest_rows(args.source_manifest, "raf_db", "test")
    target_rows = manifest_rows(args.target_manifest, "expw", "train")
    if args.au_format == "hybrid":
        validate_hybrid_cache_provenance((
            args.source_au_cache, args.source_test_au_cache, args.target_au_cache
        ))
    source_au = read_au_cache(args.source_au_cache, args.au_format)
    source_test_au = read_au_cache(args.source_test_au_cache, args.au_format)
    target_au = read_au_cache(args.target_au_cache, args.au_format)
    for path, domain, split in (
        (args.source_image_predictions, "source", "train"),
        (args.source_test_image_predictions, "source", "test"),
        (args.target_image_predictions, "target", "train"),
    ):
        validate_prediction_metadata(path, args.source_checkpoint, domain, split)
    source_image = read_image_predictions(args.source_image_predictions)
    source_test_image = read_image_predictions(args.source_test_image_predictions)
    target_image = read_image_predictions(args.target_image_predictions)
    source = complete_cases(source_rows, source_au, source_image)
    source_test = complete_cases(source_test_rows, source_test_au, source_test_image)
    target = complete_cases(target_rows, target_au, target_image)

    train_ids, validation_ids, validation_ratio, seed = source_validation_ids(
        source_rows, args.source_checkpoint
    )
    train_indices = np.asarray(
        [index for index, row in enumerate(source["rows"]) if row["sample_id"] in train_ids]
    )
    validation_indices = np.asarray(
        [
            index
            for index, row in enumerate(source["rows"])
            if row["sample_id"] in validation_ids
        ]
    )
    if len(np.unique(source["y"][train_indices])) != len(CLASSES):
        raise ValueError("RAF-DB training fold does not contain all classes")
    if len(np.unique(source["y"][validation_indices])) != len(CLASSES):
        raise ValueError("RAF-DB validation fold does not contain all classes")

    source_mean, source_scale = statistics(source["x"][train_indices])
    x_train = standardize(source["x"][train_indices], source_mean, source_scale)
    x_validation = standardize(source["x"][validation_indices], source_mean, source_scale)
    c, model = train_au_model(
        x_train,
        source["y"][train_indices],
        x_validation,
        source["y"][validation_indices],
        seed,
    )
    validation_au = model.predict_proba(x_validation)
    au_weight = choose_au_weight(
        source["y"][validation_indices],
        source["image"][validation_indices],
        validation_au,
    )

    source_mean, source_scale = statistics(source["x"])
    final_model = fit_au_model(
        standardize(source["x"], source_mean, source_scale), source["y"], c, seed
    )
    source_test_au_probabilities = final_model.predict_proba(
        standardize(source_test["x"], source_mean, source_scale)
    )
    source_test_result, source_test_fusion = evaluation_block(
        source_test["y"],
        source_test["image"],
        source_test_au_probabilities,
        au_weight,
    )
    target_mean, target_scale = statistics(target["x"])
    report = {
        "protocol": {
            "au_format": args.au_format,
            "classes": list(CLASSES),
            "au_columns": list(AU_COLUMNS),
            "image_checkpoint_kind": "source_only",
            "target_labels_used_for": "final diagnostic metrics only",
            "source_train_samples": int(len(train_indices)),
            "source_validation_samples": int(len(validation_indices)),
            "source_validation_ratio": validation_ratio,
            "source_split_seed": seed,
            "source_test_complete_case_samples": len(source_test["rows"]),
            "target_complete_case_samples": len(target["rows"]),
            "selected_c": c,
            "selected_au_fusion_weight": au_weight,
        },
        "missing_au": {
            "source_train": missing_report(source_rows, source_au),
            "source_test": missing_report(source_test_rows, source_test_au),
            "target": missing_report(target_rows, target_au),
        },
        "complete_cases": {
            "source": len(source["rows"]),
            "source_test": len(source_test["rows"]),
            "target": len(target["rows"]),
            "source_class_counts": dict(
                Counter(row["class_name"] for row in source["rows"])
            ),
            "source_test_class_counts": dict(
                Counter(row["class_name"] for row in source_test["rows"])
            ),
            "target_class_counts": dict(Counter(row["class_name"] for row in target["rows"])),
        },
        "source_validation": {},
        "source_test": source_test_result,
        "target": {},
        "domain_drop": {},
        "model": {
            "coef": final_model.coef_.tolist(),
            "intercept": final_model.intercept_.tolist(),
        },
    }
    validation_fusion = (
        (1 - au_weight) * source["image"][validation_indices] + au_weight * validation_au
    )
    report["source_validation"] = {
        "image_only": metric(source["y"][validation_indices], source["image"][validation_indices]),
        "au_only": metric(source["y"][validation_indices], validation_au),
        "image_plus_au": metric(source["y"][validation_indices], validation_fusion),
    }

    predictions = prediction_rows(
        "raf_db_test",
        "source_statistics",
        source_test,
        source_test_au_probabilities,
        source_test_fusion,
    )
    for normalization, mean, scale in (
        ("source_statistics", source_mean, source_scale),
        ("per_domain_statistics", target_mean, target_scale),
    ):
        au_probabilities = final_model.predict_proba(standardize(target["x"], mean, scale))
        target_result, fusion_probabilities = evaluation_block(
            target["y"], target["image"], au_probabilities, au_weight
        )
        report["target"][normalization] = {
            "normalization_mean": mean.tolist(),
            "normalization_scale": scale.tolist(),
            **target_result,
        }
        report["domain_drop"][normalization] = metric_drop(
            source_test_result, target_result
        )
        predictions.extend(
            prediction_rows(
                "expw_train", normalization, target, au_probabilities, fusion_probabilities
            )
        )

    args.output.mkdir(parents=True, exist_ok=True)
    inputs = {
        name: {"path": str(path.resolve()), "sha256": sha256(path)}
        for name, path in (
            ("source_manifest", args.source_manifest),
            ("target_manifest", args.target_manifest),
            ("source_checkpoint", args.source_checkpoint),
            ("source_au_cache", args.source_au_cache),
            ("source_test_au_cache", args.source_test_au_cache),
            ("target_au_cache", args.target_au_cache),
            ("source_image_predictions", args.source_image_predictions),
            ("source_test_image_predictions", args.source_test_image_predictions),
            ("target_image_predictions", args.target_image_predictions),
        )
    }
    write_json(
        args.output / "resolved_config.json",
        {
            "au_format": args.au_format,
            "source_split_seed": seed,
            "source_validation_ratio": validation_ratio,
            "regularization_grid": list(CS),
            "au_fusion_weight_grid": list(AU_WEIGHTS),
            "selection_metric_order": ["macro_f1", "balanced_accuracy", "accuracy"],
            "inputs": inputs,
        },
    )
    write_json(args.output / "report.json", report)
    write_predictions(args.output / "predictions.csv", predictions)
    return report


def main():
    print(json.dumps(run(parse_args()), indent=2))


if __name__ == "__main__":
    main()
