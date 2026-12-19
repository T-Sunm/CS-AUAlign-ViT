from pathlib import Path

import pytest
import yaml

from au_coral.training.config import load_config, nested_config


CONFIG = Path(__file__).resolve().parents[2] / "configs" / "training" / "au_coral.yaml"


def test_yaml_defaults_and_explicit_overrides(tmp_path):
    # Repository root is one level above tests/.
    path = Path(__file__).resolve().parents[2] / "configs/training/au_coral.yaml"
    config = load_config(path)
    assert config["batch_size"] == 64
    assert config["momentum"] == .9
    overridden = load_config(path, {"batch_size": 32, "device": "cpu", "steps": None})
    assert overridden["batch_size"] == 32 and overridden["device"] == "cpu"
    assert overridden["steps"] == config["steps"]
    saved = tmp_path / "resolved.yaml"
    saved.write_text(yaml.safe_dump(nested_config(overridden)))
    assert load_config(saved) == overridden


@pytest.mark.parametrize("override", [
    {"batch_size": 1}, {"steps": 0}, {"validation_interval": 0},
    {"lambda_align": float("nan")}, {"learning_rate": 0}, {"num_workers": -1},
])
def test_invalid_recipe_is_rejected(override):
    with pytest.raises(ValueError):
        load_config(CONFIG, override)
