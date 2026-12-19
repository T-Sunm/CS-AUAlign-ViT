"""Independent dataset preparation. Run with the installed project package."""

import argparse
import json
from pathlib import Path

import yaml

from cs_aualign_vit.data.manifests import CLASSES, group_split, read_jsonl, sha256, validate_rows, write_json, write_jsonl
from cs_aualign_vit.data.preprocessing import MTCNNDetector, preprocess, summarize
from cs_aualign_vit.data.readers import read_expw, read_raf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["raf_db", "expw"])
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--annotation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resplit-manifest", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/data/raf_cross_domain.yaml"))
    parser.add_argument("--benchmark-split", type=Path)
    parser.add_argument(
        "--face-boxes", type=Path, help="RAF boundingbox directory for annotated-face matching"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="Subset smoke check; always use separate output")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config["canonical_classes"] != list(CLASSES):
        parser.error("Config canonical classes differ from package mapping")
    if args.resplit_manifest:
        if any((args.dataset, args.image_root, args.annotation, args.output, args.benchmark_split, args.face_boxes, args.limit)):
            parser.error("Resplit accepts only --resplit-manifest and --config")
        source = args.resplit_manifest.resolve()
        if source.name != "processed.jsonl":
            parser.error("In-place resplit requires processed.jsonl")
        rows = read_jsonl(source)
        if not rows or {row["dataset"] for row in rows} != {"expw"}:
            parser.error("Resplit requires a processed ExpW manifest")
        validate_rows(rows)
        preparation_path = source.parent / "preparation.json"
        preparation = json.loads(preparation_path.read_text())
        split_rows = read_jsonl(source.parent / "splits.jsonl")
        journal_rows = read_jsonl(source.parent / "journal.jsonl")
        expected_ids = {row["sample_id"] for row in rows}
        if any({row["sample_id"] for row in other} != expected_ids for other in (split_rows, journal_rows)):
            parser.error("Preparation artifacts do not cover the same ExpW samples")
        split = config["expw_split"]
        for artifact in (rows, split_rows, journal_rows):
            for row in artifact:
                row["split"] = group_split(row["group_id"], split["seed"], split["ratios"])
        validate_rows(rows)
        source_info = preparation["source_info"]
        source_info.update(seed=split["seed"], ratios=split["ratios"], config_sha256=sha256(args.config))
        write_jsonl(source.parent / "splits.jsonl", split_rows)
        write_jsonl(source.parent / "journal.jsonl", journal_rows)
        write_jsonl(source, rows)
        write_json(preparation_path, preparation)
        write_json(source.parent / "summary.json", summarize(rows, source_info))
        write_json(source.parent / "status.json", {"state": "completed", "total": len(rows), "completed": len(rows), "manifest_sha256": sha256(source)})
        print(json.dumps({"manifest": str(source), "usable_counts": {name: sum(row["usable"] and row["split"] == name for row in rows) for name in ("train", "validation", "test")}}))
        return
    if not all((args.dataset, args.image_root, args.annotation, args.output)):
        parser.error("Preparation requires --dataset, --image-root, --annotation and --output")
    if args.dataset == "raf_db":
        if "aligned" in str(args.image_root).lower():
            parser.error("Task 1 requires original RAF inputs, not aligned crops")
        rows, info = read_raf(args.annotation, args.image_root, args.face_boxes)
    else:
        if args.face_boxes:
            parser.error("ExpW reference boxes already come from its annotation")
        split = config["expw_split"]
        rows, info = read_expw(
            args.annotation, args.image_root, split["seed"], split["ratios"], args.benchmark_split
        )
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        rows = rows[: args.limit]
        info["smoke_limit"] = args.limit
    info.update(annotation_sha256=sha256(args.annotation), config_sha256=sha256(args.config))
    if args.benchmark_split:
        info["benchmark_split_sha256"] = sha256(args.benchmark_split)
    prep = config["preprocessing"]
    detector = MTCNNDetector(args.device, prep["min_face_size"], prep["thresholds"])
    preprocess(
        rows,
        args.image_root,
        args.output,
        detector,
        info,
        prep["min_face_size"],
        prep["min_match_iou"],
    )
    print(json.dumps({"output": str(args.output.resolve()), "state": "completed"}))


if __name__ == "__main__":
    main()
