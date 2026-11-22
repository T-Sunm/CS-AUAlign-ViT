import csv
import importlib.util
import json
from pathlib import Path


def load_script():
    path = Path(__file__).parents[1] / "scripts" / "extract_au_prediction_cache.py"
    spec = importlib.util.spec_from_file_location("extract_au_prediction_cache", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_filter_and_cache_round_trip(tmp_path):
    script = load_script()
    manifest = tmp_path / "processed.jsonl"
    manifest.write_text("".join(
        json.dumps(row) + "\n"
        for row in (
            {"sample_id": "keep", "split": "train", "usable": True, "processed_path": "a.jpg"},
            {"sample_id": "null", "split": "train", "usable": True, "processed_path": None},
            {"sample_id": "test", "split": "test", "usable": True, "processed_path": "b.jpg"},
        )
    ))
    rows = script.read_manifest(manifest, "train")
    assert rows == [{"sample_id": "keep", "image_path": str((tmp_path / "a.jpg").resolve())}]

    output = tmp_path / "cache.csv"
    records = {"keep": script.success_record("keep", ("AU12",), (0.75,))}
    script.save_cache(records, output, ("AU12",))
    assert script.load_cache(output, ("AU12",)) == {
        "keep": {"sample_id": "keep", "status": "success", "reason": "", "AU12": "0.75"}
    }
    assert list(csv.DictReader(output.open()))[0]["AU12"] == "0.75"
