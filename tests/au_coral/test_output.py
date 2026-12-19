import json

import pytest

from au_coral.training.output import default_output, restart_output


def test_default_names_are_stable():
    assert str(default_output("A", "train")).startswith("runs/au-coral/a-seed42-")
    assert str(default_output("B", "train")).startswith("runs/au-coral/b-seed42-")
    assert default_output("B", "evaluate") != default_output("B", "train")


def test_restart_clears_owned_artifacts_in_same_directory(tmp_path):
    architecture = {"run": "B"}
    (tmp_path / "resolved_config.json").write_text(json.dumps({"architecture": architecture}))
    (tmp_path / "last.pt").write_bytes(b"old checkpoint")
    (tmp_path / "metrics.jsonl").write_text("old log")
    restart_output(tmp_path, architecture)
    assert tmp_path.is_dir() and not list(tmp_path.iterdir())


def test_restart_refuses_wrong_run_or_unknown_files_before_deleting(tmp_path):
    metadata = tmp_path / "resolved_config.json"
    metadata.write_text(json.dumps({"architecture": {"run": "A"}}))
    with pytest.raises(ValueError, match="architecture"):
        restart_output(tmp_path, {"run": "B"})
    notes = tmp_path / "notes.txt"
    notes.write_text("keep")
    with pytest.raises(ValueError, match="unrecognized"):
        restart_output(tmp_path, {"run": "A"})
    assert notes.read_text() == "keep" and metadata.exists()
