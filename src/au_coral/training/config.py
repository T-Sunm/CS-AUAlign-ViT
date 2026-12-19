"""YAML training recipe with explicit CLI overrides."""
import math
from pathlib import Path

import yaml


def load_config(path, overrides=None):
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("training"), dict) or not isinstance(raw.get("loss"), dict):
        raise ValueError("Config requires training and loss mappings")
    config = dict(raw["training"])
    config["lambda_align"] = raw["loss"].get("lambda_align")
    config.update({key: value for key, value in (overrides or {}).items() if value is not None})
    for key in ("steps", "batch_size", "validation_interval", "num_workers", "seed"):
        value = config.get(key)
        minimum = 0 if key in {"num_workers", "seed"} else (2 if key == "batch_size" else 1)
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid training.{key}")
    if config["seed"] != 42:
        raise ValueError("This baseline protocol currently uses seed 42")
    for key in ("learning_rate", "momentum", "weight_decay", "lambda_align"):
        value = config.get(key)
        if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key}")
    if config["learning_rate"] == 0:
        raise ValueError("learning_rate must be positive")
    if not isinstance(config.get("device"), str) or not config["device"]:
        raise ValueError("training.device is required")
    return config


def nested_config(config):
    return {"training": {k: v for k, v in config.items() if k != "lambda_align"},
            "loss": {"lambda_align": config["lambda_align"]}}
