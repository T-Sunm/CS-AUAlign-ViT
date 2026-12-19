"""Run with PYTHONPATH=src python -m au_coral."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from .data.au_cache import AUCache, AU_IDS
from .data.datasets import FaceDataset
from .data.manifests import CLASSES, sha256
from .data.transforms import _seed_worker, build_transform
from .data.splits import stratified_split_indices
from .data.cached_faces import CachedFaces
from .models.source import build_swin_t
from .models.au_coral import AUCoral
from .training.checkpoints import load_checkpoint
from .training.engine import evaluate, train
from .training.config import load_config, nested_config
from .data.stream import BatchStream
from .training.contracts import validate_reference
from .training.output import default_output, restart_output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--config", type=Path, default=Path("configs/training/au_coral.yaml"))
    parser.add_argument("--run", choices=("M0", "A", "B", "C", "D"), required=True)
    parser.add_argument("--source-checkpoint", type=Path,
                        default=Path("runs/source-pretraining-val/best.pt"))
    for name in ("source-manifest", "target-manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Default: runs/au-coral/<run>-seed42-YYYYMMDD-HHMMSS")
    for name in ("source-au-cache", "target-au-cache", "checkpoint"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--evaluation-au-cache", type=Path,
                        help="Separate complete target test cache; mapping/scaling must match training")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--lambda-align", type=float)
    parser.add_argument("--validation-interval", type=int)
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--pooling", choices=("attention", "uniform", "direct"), default="attention")
    parser.add_argument("--shuffle-train", action="store_true")
    parser.add_argument("--shuffle-eval", action="store_true")
    parser.add_argument("--freeze-head", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", nargs="?", const="auto", help="Continue OUTPUT/last.pt")
    mode.add_argument("--restart", action="store_true",
                      help="Discard this run's existing artifacts and train from step zero")
    parser.add_argument("--reference-run", type=Path, help="Run directory with the matched protocol")
    args = parser.parse_args(argv)
    if (args.restart or args.resume == "auto") and args.output is None:
        parser.error("--restart and bare --resume require --output identifying the existing run")
    if args.resume and args.resume != "auto" and args.output is None:
        args.output = Path(args.resume).parent
    args.output = args.output or default_output(args.run, args.action, args.pooling,
                                               args.shuffle_train, args.freeze_head)
    if args.resume:
        args.resume = args.output / "last.pt" if args.resume == "auto" else Path(args.resume)
        if not args.resume.is_file():
            parser.error(f"No checkpoint at {args.resume}; use --restart to start from step zero")
    if args.restart and args.action != "train":
        parser.error("--restart is only supported for training")
    if args.resume and (args.action != "train" or args.resume.name != "last.pt"
                        or args.resume.parent.resolve() != args.output.resolve()):
        parser.error("Resume requires training and OUTPUT/last.pt")
    overrides = {key: getattr(args, key) for key in (
        "steps", "batch_size", "learning_rate", "lambda_align", "validation_interval",
        "device", "num_workers",
    )}
    try:
        config = load_config(args.config, overrides)
    except ValueError as error:
        parser.error(str(error))
    args.device, args.num_workers = config["device"], config["num_workers"]
    use_au = args.run in {"C", "D"}
    if args.evaluation_au_cache and (args.action != "evaluate" or not use_au):
        parser.error("--evaluation-au-cache requires C/D evaluation")
    if args.action == "train" and (args.run == "M0" or args.checkpoint or args.shuffle_eval):
        parser.error("Train requires A-D from source initialization")
    if args.action == "evaluate" and ((args.run == "M0") == bool(args.checkpoint)):
        parser.error("Evaluate M0 without a checkpoint, A-D with --checkpoint")
    if (args.shuffle_train or args.shuffle_eval) and not use_au:
        parser.error("AU shuffle requires C/D")
    if args.shuffle_train and args.run != "D":
        parser.error("Train-shuffle control is D")
    if not use_au and args.pooling != "attention":
        parser.error("Pooling ablations require C/D")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    paths = {"source_checkpoint": args.source_checkpoint, "source_manifest": args.source_manifest,
             "target_manifest": args.target_manifest}
    if use_au:
        if not all((args.source_au_cache, args.target_au_cache)):
            parser.error("C/D require source and target hybrid AU caches")
        metadata = []
        for key in ("source_au_cache", "target_au_cache"):
            path = getattr(args, key)
            sidecar = path.with_suffix(".json")
            if not sidecar.is_file():
                parser.error(f"Missing hybrid cache metadata: {sidecar}")
            info = json.loads(sidecar.read_text())
            if info.get("au_order") != list(AU_IDS) or not info.get("selection") or not info.get("scales"):
                parser.error(f"Invalid hybrid AU metadata: {sidecar}")
            metadata.append(info)
            paths[key] = path
            paths[key + "_metadata"] = sidecar
        if any(metadata[0][key] != metadata[1][key] for key in ("selection", "scales")):
            parser.error("Source/target hybrid detector mapping or scaling differs")
    identities = {key: sha256(path) for key, path in paths.items()}
    evaluation_cache_identity = None
    if args.evaluation_au_cache:
        sidecar = args.evaluation_au_cache.with_suffix(".json")
        info = json.loads(sidecar.read_text())
        if any(info.get(key) != metadata[1].get(key) for key in ("au_order", "selection", "scales")):
            parser.error("Evaluation AU mapping/order/scaling differs from training")
        evaluation_cache_identity = {"cache_sha256": sha256(args.evaluation_au_cache),
                                     "metadata_sha256": sha256(sidecar)}
    source = build_swin_t(weights=None)
    original = load_checkpoint(args.source_checkpoint, source)
    model = AUCoral(source, args.pooling if use_au else "none").to(args.device)
    model.source.source_prototypes.requires_grad_(not args.freeze_head)
    architecture = {"run": args.run, "pooling": model.pooling, "freeze_head": args.freeze_head,
                    "shuffle_train": args.shuffle_train}
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if state["contract"]["inputs"] != identities or state["contract"]["architecture"] != architecture:
            parser.error("Evaluation inputs or architecture differ from training")
        # The saved recipe governs evaluation; device/workers are runtime choices.
        config.update(state["contract"]["config"])
        config.update(device=args.device, num_workers=args.num_workers)
        model.load_state_dict(state["model"])
    if args.action == "train":
        for key in ("steps", "batch_size", "validation_interval"):
            if config[key] is None or config[key] < (2 if key == "batch_size" else 1):
                parser.error(f"Supply a positive --{key.replace('_', '-')}")
        if args.run in {"B", "D"} and config["lambda_align"] <= 0:
            parser.error("B/D require positive loss.lambda_align")
    contract = {"inputs": identities, "architecture": architecture, "config": config,
                "classes": list(CLASSES), "seed": 42,
                "preprocessing": original["preprocessing_config"],
                "data_policy": "seeded_samples_v1_drop_last_cycle",
                "source_validation": {key: original["training_config"][key]
                                      for key in ("validation_ratio", "seed")}}
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if resume is not None and resume.get("schema_version") != 2:
        parser.error("This checkpoint predates resumable training; start a new run")
    if args.output.exists() and any(args.output.iterdir()) and not (args.resume or args.restart):
        parser.error("Run already exists: use --resume to continue or --restart to start over")
    args.output.mkdir(parents=True, exist_ok=True)

    def save_contract():
        (args.output / "resolved_config.json").write_text(json.dumps(contract, indent=2))
        (args.output / "resolved_config.yaml").write_text(
            yaml.safe_dump(nested_config(config), sort_keys=False))
        identity_path = args.output / "run_identity.json"
        if not identity_path.exists():
            identity_path.write_text(json.dumps({"run_id": args.output.name, "restart_count": 0}, indent=2))
    preprocessing = original["preprocessing_config"]
    caches = [AUCache(p) if use_au else None for p in (args.source_au_cache, args.target_au_cache)]
    if args.evaluation_au_cache:
        caches[1] = AUCache(args.evaluation_au_cache)
    coverage_reports = {}

    def save_coverage():
        for role, coverage in coverage_reports.items():
            (args.output / f"{role}_au_coverage.json").write_text(json.dumps(coverage, indent=2))

    def dataset(manifest, role, training, cache):
        faces = FaceDataset(manifest, role, transform=build_transform(training, **preprocessing))
        if cache is not None:
            coverage = cache.coverage(row["sample_id"] for row in faces.samples)
            if role == "evaluation" and coverage["missing_records"]:
                raise ValueError(f"Evaluation AU cache is missing {coverage['missing_records']} records; "
                                 "provide a complete --evaluation-au-cache")
            if not coverage["any_valid_records"]:
                raise ValueError("No valid AU scores for this dataset/split")
            coverage_reports[role] = coverage
        return CachedFaces(faces, cache)

    def loader(data, training=False, offset=0):
        result = DataLoader(data, batch_size=config["batch_size"], shuffle=training,
                            drop_last=training, num_workers=args.num_workers,
                            worker_init_fn=_seed_worker,
                            generator=torch.Generator().manual_seed(42 + offset))
        if not len(result):
            raise ValueError("Empty loader")
        return result

    if args.action == "evaluate":
        save_contract()
        data = dataset(args.target_manifest, "evaluation", False, caches[1])
        if len(data) != 30370:
            raise ValueError("Expected the locked 30,370-image ExpW test split")
        save_coverage()
        generator = torch.Generator().manual_seed(46) if args.shuffle_eval else None
        metadata = {**contract, "shuffle_eval": args.shuffle_eval,
                    "evaluation_au_cache": evaluation_cache_identity,
                    "checkpoint_sha256": sha256(args.checkpoint or args.source_checkpoint)}
        (args.output / "resolved_config.json").write_text(json.dumps(metadata, indent=2))
        evaluate(model, loader(data), args.device, args.output, generator)
        return
    training = dataset(args.source_manifest, "source_train", True, caches[0])
    validation = dataset(args.source_manifest, "source_train", False, caches[0])
    train_ids, val_ids = stratified_split_indices(training.faces.samples,
                                                original["training_config"]["validation_ratio"],
                                                original["training_config"]["seed"])
    split = {key: [training.faces.samples[i]["sample_id"] for i in indices]
             for key, indices in (("train", train_ids), ("validation", val_ids))}
    target = dataset(args.target_manifest, "target_adaptation", True, caches[1])
    split["target_train"] = [row["sample_id"] for row in target.faces.samples]
    contract["split_sha256"] = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    if resume is not None:
        if resume["contract"] != contract:
            parser.error("Resume contract changed: check split, batch size, recipe and input hashes")
        if json.loads((args.output / "resolved_config.json").read_text()) != contract:
            parser.error("Run metadata differs from resume checkpoint")
        if json.loads((args.output / "source_split.json").read_text()) != split:
            parser.error("Saved split IDs differ")
        if not 0 < resume["step"] <= config["steps"]:
            parser.error("Invalid resume step")
    if args.reference_run:
        reference = json.loads((args.reference_run / "resolved_config.json").read_text())
        allowed = {"A": {"A"}, "B": {"A", "B"}, "C": {"A", "C"}, "D": {"C", "D"}}
        if reference["architecture"]["run"] not in allowed[args.run]:
            parser.error("Reference must be A for B/C, C for D, or the same run for controls")
        try:
            validate_reference(reference, contract)
        except ValueError as error:
            parser.error(str(error))
    runtime = {**config, **architecture, "device": args.device}
    source_stream = BatchStream(Subset(training, train_ids), config["batch_size"], 42, args.num_workers)
    target_stream = BatchStream(target, config["batch_size"], 43, args.num_workers)
    validation_loader = loader(Subset(validation, val_ids), offset=2)
    if args.restart:
        if args.reference_run and args.reference_run.resolve() == args.output.resolve():
            parser.error("Restart reference must be another run")
        try:
            identity_path = args.output / "run_identity.json"
            identity = json.loads(identity_path.read_text()) if identity_path.exists() else {
                "run_id": args.output.name, "restart_count": 0}
            restart_output(args.output, architecture)
            identity["restart_count"] += 1
            identity_path.write_text(json.dumps(identity, indent=2))
        except ValueError as error:
            parser.error(str(error))
    if not args.resume:
        save_contract()
        print(f"Run directory: {args.output}", flush=True)
        save_coverage()
        (args.output / "source_split.json").write_text(json.dumps(split, indent=2))
        if args.reference_run:
            (args.output / "reference_run.json").write_text(json.dumps({
                "path": str(args.reference_run.resolve()),
                "contract_sha256": sha256(args.reference_run / "resolved_config.json"),
            }, indent=2))
    train(model, source_stream, target_stream, validation_loader,
          runtime, contract, args.output, resume=resume)


if __name__ == "__main__":
    main()
