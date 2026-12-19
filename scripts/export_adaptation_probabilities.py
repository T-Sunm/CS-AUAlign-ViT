"""Export per-sample image probabilities from a source or adaptation checkpoint."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cs_aualign_vit.data.datasets import FaceDataset
from cs_aualign_vit.data.manifests import CLASSES, write_json
from cs_aualign_vit.data.transforms import build_transform
from cs_aualign_vit.models import POSTBCSModel, PrototypeBanks
from cs_aualign_vit.training.adaptation import ADAPTATION_CHECKPOINT_VERSION
from cs_aualign_vit.training.source_pretraining import CHECKPOINT_VERSION


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--checkpoint-kind", choices=("source", "adaptation"), default="source"
    )
    parser.add_argument("--source-checkpoint", type=Path)
    parser.add_argument("--domain", choices=("source", "target"), required=True)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch-size must be positive and num-workers must be non-negative")
    if args.output.suffix.lower() != ".csv":
        parser.error("output must be a .csv file")
    return args


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(checkpoint, checkpoint_kind, source_checkpoint, device):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if checkpoint_kind == "source":
        if state.get("schema_version") != CHECKPOINT_VERSION:
            raise ValueError("Unsupported source checkpoint schema")
        if state.get("class_mapping") != list(CLASSES):
            raise ValueError("Source checkpoint class mapping differs from the data pipeline")
        preprocessing = state.get("preprocessing_config")
        if not isinstance(preprocessing, dict):
            raise ValueError("Source checkpoint is missing preprocessing configuration")
        model = POSTBCSModel.from_source_checkpoint(checkpoint).to(device)
        banks = PrototypeBanks.from_source_checkpoint(
            checkpoint, feature_dim=model.feature_dim
        ).to(device)
        model.eval()
        banks.eval()
        return state, Path(checkpoint), preprocessing, model, banks

    if state.get("schema_version") not in {3, ADAPTATION_CHECKPOINT_VERSION}:
        raise ValueError("Unsupported adaptation checkpoint schema")
    if not state.get("boundary_completed"):
        raise ValueError("Probability export requires a completed adaptation boundary")
    if state.get("class_mapping") != list(CLASSES):
        raise ValueError("Adaptation checkpoint class mapping differs from the data pipeline")
    source_checkpoint = source_checkpoint or state.get("source_checkpoint")
    if source_checkpoint is None:
        raise ValueError("A source checkpoint is required to rebuild the adaptation model")
    source_checkpoint = Path(source_checkpoint)
    source_state = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
    preprocessing = source_state.get("preprocessing_config")
    if not isinstance(preprocessing, dict):
        raise ValueError("Source checkpoint is missing preprocessing configuration")
    config = state.get("config", {})
    au_mode = config.get("au_mode", "off")
    model = POSTBCSModel.from_source_checkpoint(
        source_checkpoint,
        au_mode=au_mode,
        g_scale=config.get("au_g_scale", 1.0),
    ).to(device)
    banks = PrototypeBanks.from_source_checkpoint(
        source_checkpoint, feature_dim=model.feature_dim
    ).to(device)
    model.load_state_dict(state["model_state_dict"])
    banks.load_state_dict(state["prototype_state_dict"])
    model.eval()
    banks.eval()
    return state, source_checkpoint, preprocessing, model, banks


def build_diagnostic_loader(
    manifest, domain, split, preprocessing, batch_size, num_workers
):
    role = (
        "evaluation"
        if split == "test"
        else ("source_train" if domain == "source" else "target_features")
    )
    dataset = FaceDataset(
        manifest,
        role,
        split=split,
        transform=build_transform(False, **preprocessing),
        include_sample_id=True,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )


@torch.no_grad()
def run(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    state, source_checkpoint, preprocessing, model, banks = load_model(
        args.checkpoint, args.checkpoint_kind, args.source_checkpoint, device
    )
    loader = build_diagnostic_loader(
        args.manifest,
        args.domain,
        args.split,
        preprocessing,
        args.batch_size,
        args.num_workers,
    )
    rows = []
    for batch in loader:
        images, sample_ids = batch[0].to(device), batch[-1]
        norm = model.source_norm if args.domain == "source" else model.target_norm
        features = model._pool(model._native_tokens(images, args.domain), norm)
        logits = (
            banks.source_logits(features)
            if args.domain == "source"
            else banks.target_logits(features)
        )
        probabilities = F.softmax(logits, dim=1).cpu().tolist()
        for sample_id, values in zip(sample_ids, probabilities, strict=True):
            row = {"sample_id": sample_id}
            row.update(
                {
                    f"prob_{name}": value
                    for name, value in zip(CLASSES, values, strict=True)
                }
            )
            rows.append(row)
    if not rows:
        raise ValueError("Diagnostic loader is empty")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    fields = ["sample_id", *[f"prob_{name}" for name in CLASSES]]
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, args.output)
    metadata = {
        "domain": args.domain,
        "split": args.split,
        "checkpoint_kind": args.checkpoint_kind,
        "samples": len(rows),
        "branch": args.domain,
        "prototype_bank": args.domain,
        "completed_epoch": state.get("completed_epoch", state.get("epoch")),
        "manifest": {"path": str(args.manifest.resolve()), "sha256": sha256(args.manifest)},
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": sha256(args.checkpoint),
        },
        "source_checkpoint": {
            "path": str(source_checkpoint.resolve()),
            "sha256": sha256(source_checkpoint),
        },
    }
    write_json(args.output.with_suffix(".metadata.json"), metadata)
    return metadata


def main():
    print(json.dumps(run(parse_args()), indent=2))


if __name__ == "__main__":
    main()
