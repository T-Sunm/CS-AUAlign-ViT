import json
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from au_coral.data.stream import BatchStream
from au_coral.training import engine


class Samples(Dataset):
    def __len__(self):
        return 10

    def __getitem__(self, index):
        return {"image": torch.tensor([float(index), random.random(), np.random.rand(), torch.rand(()).item()]),
                "p": torch.full((12,), index / 10), "valid": torch.ones(12, dtype=torch.bool),
                "label": index % 7, "id": str(index)}


@pytest.mark.parametrize("workers", [0, 2])
def test_cursor_and_augmentation_survive_prefetch_and_cycle(workers):
    uninterrupted = BatchStream(Samples(), 3, 42, workers)
    for _ in range(2):
        next(uninterrupted)
    resumed = BatchStream(Samples(), 3, 42, workers)
    resumed.load_state_dict(uninterrupted.state_dict())
    for _ in range(4):
        a, b = next(uninterrupted), next(resumed)
        assert a["id"] == b["id"]
        torch.testing.assert_close(a["image"], b["image"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="contract changed"):
        BatchStream(Samples(), 2, 42, workers).load_state_dict(uninterrupted.state_dict())


class Source(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(4, 4), nn.Dropout(.2))
        self.head = nn.Linear(4, 7)

    def forward(self, x):
        g = self.backbone(x)
        return g, self.head(g)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = Source()
        self.fusion = nn.Linear(12, 4, bias=False)
        nn.init.zeros_(self.fusion.weight)

    def forward(self, x, p, valid):
        g = self.source.backbone(x)
        z = g + self.fusion(p * valid)
        return {"g": g, "z": z, "logits": self.source.head(z), "attention": None}


def test_resume_matches_uninterrupted_optimizer_scheduler_rng_and_metrics(tmp_path, monkeypatch):
    config = {"device": "cpu", "learning_rate": .001, "momentum": .9, "weight_decay": .001,
              "steps": 6, "batch_size": 3, "validation_interval": 2,
              "shuffle_train": True, "run": "D", "lambda_align": .1}
    contract = {"config": config}

    def run(path, resume=None):
        path.mkdir(exist_ok=True)
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        validation = DataLoader(Samples(), batch_size=3,
                                generator=torch.Generator().manual_seed(44))
        engine.train(Model(), BatchStream(Samples(), 3, 42, 0), BatchStream(Samples(), 3, 43, 0),
                     validation, config, contract, path, resume)

    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run(full)
    save = engine.atomic_save

    def interrupt_after_checkpoint(state, path):
        save(state, path)
        if path.name == "last.pt" and state["step"] == 2:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(engine, "atomic_save", interrupt_after_checkpoint)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run(resumed)
    monkeypatch.setattr(engine, "atomic_save", save)
    snapshot = torch.load(resumed / "last.pt", weights_only=True)
    run(resumed, snapshot)
    expected = torch.load(full / "last.pt", weights_only=True)
    actual = torch.load(resumed / "last.pt", weights_only=True)
    for key in expected["model"]:
        torch.testing.assert_close(actual["model"][key], expected["model"][key], rtol=0, atol=0)
    assert actual["scheduler"] == expected["scheduler"]
    assert actual["best_step"] == expected["best_step"]
    for key in expected["optimizer"]["state"]:
        torch.testing.assert_close(actual["optimizer"]["state"][key]["momentum_buffer"],
                                   expected["optimizer"]["state"][key]["momentum_buffer"], rtol=0, atol=0)
    assert json.loads((full / "summary.json").read_text()) == json.loads((resumed / "summary.json").read_text())
    assert (full / "metrics.jsonl").read_text() == (resumed / "metrics.jsonl").read_text()
