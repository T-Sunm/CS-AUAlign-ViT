import importlib.util
from pathlib import Path


def load_script():
    path = Path(__file__).parents[1] / "scripts" / "build_hybrid_au_cache.py"
    spec = importlib.util.spec_from_file_location("build_hybrid_au_cache", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_records_selects_scales_and_preserves_channel_validity():
    script = load_script()
    aus = [f"AU{au}" for au in script.AU_IDS]
    selection = {
        au: "Py-Feat" if index % 2 else "OpenGraphAU-R50-S1"
        for index, au in enumerate(aus)
    }
    scales = dict.fromkeys(aus, (0.2, 0.8))
    pyfeat = {"sample": {"status": "success", **dict.fromkeys(aus, "0.5")}}
    opengraph = {"sample": {"status": "failed", **dict.fromkeys(aus, "")}}

    rows, valid_counts = script.build_records(pyfeat, opengraph, selection, scales)

    row = rows[0]
    for index, au_id in enumerate(script.AU_IDS):
        expected_valid = index % 2
        assert row[f"au_{au_id}_valid"] == expected_valid
        assert row[f"au_{au_id}_intensity"] == (0.5 if expected_valid else 0.0)
        assert valid_counts[f"AU{au_id}"] == expected_valid
