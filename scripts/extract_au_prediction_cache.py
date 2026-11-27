"""Extract resumable Py-Feat or OpenGraphAU probability caches in batches."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from time import perf_counter

PYFEAT_AUS = (
    "AU1", "AU2", "AU4", "AU5", "AU6", "AU7", "AU9", "AU10", "AU11", "AU12",
    "AU14", "AU15", "AU17", "AU20", "AU23", "AU24", "AU25", "AU26", "AU28", "AU43",
)
OPENGRAPH_AUS = (
    "AU1", "AU2", "AU4", "AU5", "AU6", "AU7", "AU9", "AU10", "AU11", "AU12",
    "AU13", "AU14", "AU15", "AU16", "AU17", "AU18", "AU19", "AU20", "AU22", "AU23",
    "AU24", "AU25", "AU26", "AU27", "AU32", "AU38", "AU39", "AUL1", "AUR1", "AUL2",
    "AUR2", "AUL4", "AUR4", "AUL6", "AUR6", "AUL10", "AUR10", "AUL12", "AUR12",
    "AUL14", "AUR14",
)
assert len(OPENGRAPH_AUS) == 41 and OPENGRAPH_AUS[9] == "AU12"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=("pyfeat", "opengraphau"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--flush-every", type=int, default=20, help="Save after this many batches")
    parser.add_argument("--opengraph-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    return parser.parse_args()


def read_manifest(path, split):
    path = Path(path).resolve()
    rows = []
    seen = set()
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != split or not row.get("usable") or not row.get("processed_path"):
                continue
            sample_id = row.get("sample_id")
            if not sample_id or sample_id in seen:
                raise ValueError(f"Duplicate or empty sample_id in {path}: {sample_id!r}")
            seen.add(sample_id)
            rows.append({
                "sample_id": sample_id,
                "image_path": str((path.parent / row["processed_path"]).resolve()),
            })
    return rows


def load_cache(path, au_columns):
    path = Path(path)
    if not path.exists():
        return {}
    required = {"sample_id", "status", "reason", *au_columns}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if required != set(reader.fieldnames or ()):
            raise ValueError(f"Existing cache has an incompatible schema: {path}")
        records = {}
        for row in reader:
            sample_id = row["sample_id"]
            if not sample_id or sample_id in records or row["status"] not in {"success", "failed"}:
                raise ValueError(f"Existing cache contains an invalid row: {path}")
            records[sample_id] = row
    return records


def save_cache(records, output, au_columns):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["sample_id", "status", "reason", *au_columns]
        )
        writer.writeheader()
        writer.writerows(records[sample_id] for sample_id in sorted(records))
    os.replace(temporary, output)


def success_record(sample_id, au_columns, scores):
    if len(scores) != len(au_columns):
        raise ValueError(f"Expected {len(au_columns)} AU scores, got {len(scores)}")
    return {
        "sample_id": sample_id,
        "status": "success",
        "reason": "",
        **{column: float(score) for column, score in zip(au_columns, scores)},
    }


def failed_record(sample_id, au_columns, reason):
    return {
        "sample_id": sample_id,
        "status": "failed",
        "reason": reason,
        **dict.fromkeys(au_columns, ""),
    }


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def extract_pyfeat(rows, records, args):
    import torch
    from feat import Detector

    device = args.device
    if device.startswith("cuda:"):
        torch.cuda.set_device(torch.device(device))
        device = "cuda"
    detector = Detector(au_model="xgb", device=device)
    source_columns = {column: f"AU{int(column[2:]):02d}" for column in PYFEAT_AUS}
    for index, batch in enumerate(chunks(rows, args.batch_size), start=1):
        paths = [row["image_path"] for row in batch]
        try:
            detections = detector.detect_image(
                paths, output_size=256, batch_size=args.batch_size
            )
            if "input" not in detections.columns or any(
                column not in detections.columns for column in source_columns.values()
            ):
                raise ValueError("Py-Feat returned an unexpected AU schema")
            first_faces = detections[["input", *source_columns.values()]].drop_duplicates("input")
            by_path = {str(row["input"]): row for _, row in first_faces.iterrows()}
            for row in batch:
                detection = by_path.get(row["image_path"])
                if detection is None:
                    records[row["sample_id"]] = failed_record(
                        row["sample_id"], PYFEAT_AUS, "No face detected"
                    )
                else:
                    records[row["sample_id"]] = success_record(
                        row["sample_id"], PYFEAT_AUS,
                        [detection[source_columns[column]] for column in PYFEAT_AUS],
                    )
        except Exception as error:  # noqa: BLE001 - detector failures belong in the cache
            reason = f"{type(error).__name__}: {error}"
            for row in batch:
                records[row["sample_id"]] = failed_record(row["sample_id"], PYFEAT_AUS, reason)
        if index % args.flush_every == 0:
            save_cache(records, args.output, PYFEAT_AUS)
            print(f"Cached {len(records)} records in {args.output}", flush=True)


def build_opengraph_model(args):
    import torch

    root = args.opengraph_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import model.ANFL as anfl
    import model.resnet as resnet

    anfl.resnet50 = lambda: resnet.resnet50(pretrained=False)
    model = anfl.MEFARG(
        num_main_classes=27,
        num_sub_classes=14,
        backbone="resnet50",
        neighbor_num=4,
        metric="dots",
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = {
        key.removeprefix("module."): value
        for key, value in checkpoint["state_dict"].items()
    }
    model.load_state_dict(state, strict=True)
    return model.to(args.device).eval()


def extract_opengraph(rows, records, args):
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class FaceDataset(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            row = rows[index]
            with Image.open(row["image_path"]) as image_file:
                image = transform(image_file.convert("RGB"))
            return row["sample_id"], image

    loader = DataLoader(
        FaceDataset(),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    model = build_opengraph_model(args)
    with torch.inference_mode():
        for index, (sample_ids, images) in enumerate(loader, start=1):
            scores = model(images.to(args.device, non_blocking=True)).cpu().numpy()
            if scores.shape != (len(sample_ids), len(OPENGRAPH_AUS)):
                raise ValueError(f"Unexpected OpenGraphAU output shape: {scores.shape}")
            if not np.isfinite(scores).all() or scores.min() < -1e-6 or scores.max() > 1 + 1e-6:
                raise ValueError("OpenGraphAU returned invalid probabilities")
            for sample_id, prediction in zip(sample_ids, scores):
                records[sample_id] = success_record(sample_id, OPENGRAPH_AUS, prediction)
            if index % args.flush_every == 0:
                save_cache(records, args.output, OPENGRAPH_AUS)
                print(f"Cached {len(records)} records in {args.output}", flush=True)


def validate_args(args):
    if args.batch_size is None:
        args.batch_size = 16 if args.detector == "pyfeat" else 64
    if args.batch_size < 1 or args.num_workers < 0 or args.flush_every < 1:
        raise ValueError("batch-size and flush-every must be positive; num-workers cannot be negative")
    if args.detector == "opengraphau":
        if args.opengraph_root is None or not args.opengraph_root.is_dir():
            raise ValueError("--opengraph-root must point to the OpenGraphAU repository")
        if args.checkpoint is None or not args.checkpoint.is_file():
            raise ValueError("--checkpoint must point to the ResNet-50 stage-1 checkpoint")


def run(args):
    import torch

    validate_args(args)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    args.manifest = args.manifest.resolve()
    args.output = args.output.resolve()
    au_columns = PYFEAT_AUS if args.detector == "pyfeat" else OPENGRAPH_AUS
    rows = read_manifest(args.manifest, args.split)
    if not rows:
        raise ValueError(f"No usable {args.split!r} samples found in {args.manifest}")
    records = load_cache(args.output, au_columns)
    extra_ids = set(records) - {row["sample_id"] for row in rows}
    if extra_ids:
        raise ValueError("Existing cache contains samples outside the selected manifest and split")
    pending = [row for row in rows if records.get(row["sample_id"], {}).get("status") != "success"]

    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    started = perf_counter()
    if pending:
        if args.detector == "pyfeat":
            extract_pyfeat(pending, records, args)
        else:
            extract_opengraph(pending, records, args)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = perf_counter() - started
    save_cache(records, args.output, au_columns)

    sample_ids = {row["sample_id"] for row in rows}
    success = sum(records.get(sample_id, {}).get("status") == "success" for sample_id in sample_ids)
    metadata = {
        "detector": args.detector,
        "device": args.device,
        "batch_size": args.batch_size,
        "images": len(rows),
        "success": success,
        "failed": len(rows) - success,
        "processed_this_run": len(pending),
        "elapsed_seconds": elapsed,
        "channel_order": au_columns,
    }
    metadata_path = args.output.with_suffix(".json")
    temporary = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    os.replace(temporary, metadata_path)
    return metadata


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
