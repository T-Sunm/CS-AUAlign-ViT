"""Stable run names and explicit restart of owned training artifacts."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path


def default_output(run, action, pooling="attention", shuffle=False, freeze_head=False):
    parts = [run.lower()]
    if pooling != "attention":
        parts.append(pooling)
    if shuffle:
        parts.append("shuffled")
    if freeze_head:
        parts.append("frozen-head")
    parts.append("seed42")
    if action == "evaluate":
        parts.append("evaluation")
    parts.append(datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%Y%m%d-%H%M%S"))
    return Path("runs/au-coral") / "-".join(parts)


def restart_output(path, architecture):
    """Only called on explicit --restart, after input/recipe validation."""
    if not path.exists() or not any(path.iterdir()):
        return
    metadata = path / "resolved_config.json"
    if not metadata.is_file() or json.loads(metadata.read_text()).get("architecture") != architecture:
        raise ValueError("Restart directory does not belong to this run/architecture")
    owned = {"run_identity.json", "resolved_config.json", "resolved_config.yaml", "source_split.json",
             "reference_run.json", "metrics.jsonl", "summary.json", "last.pt", "best.pt",
             "source_train_au_coverage.json", "target_adaptation_au_coverage.json",
             "last.pt.tmp", "best.pt.tmp", "metrics.tmp"}
    files = list(path.iterdir())
    if any(p.name not in owned or not p.is_file() or p.is_symlink() for p in files):
        raise ValueError("Restart refused: run directory contains unrecognized files")
    for file in files:
        file.unlink()
