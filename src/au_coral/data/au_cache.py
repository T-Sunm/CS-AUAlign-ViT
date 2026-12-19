"""Validated hybrid AU scores indexed by sample ID."""
import csv
from pathlib import Path

import torch

AU_IDS = (1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)

class AUCache:
    def __init__(self, path):
        values = [f"au_{au}_intensity" for au in AU_IDS]
        validity = [f"au_{au}_valid" for au in AU_IDS]
        self.records = {}
        with Path(path).open(newline="") as stream:
            reader = csv.DictReader(stream)
            if {"sample_id", *values, *validity} - set(reader.fieldnames or []):
                raise ValueError("Incomplete hybrid AU cache schema")
            for row in reader:
                sid = row["sample_id"]
                if not sid or sid in self.records:
                    raise ValueError("Missing or duplicate AU sample ID")
                if any(row[key] not in {"0", "1"} for key in validity):
                    raise ValueError("Invalid AU validity")
                p = torch.tensor([float(row[key]) for key in values])
                valid = torch.tensor([row[key] == "1" for key in validity])
                if not torch.isfinite(p).all() or ((p < 0) | (p > 1)).any():
                    raise ValueError("AU scores must be finite in [0, 1]")
                if (p[~valid] != 0).any():
                    raise ValueError("Invalid AU channels must be zero")
                self.records[sid] = p, valid

    def get(self, sample_id):
        p, valid = self.records.get(sample_id, (torch.zeros(12), torch.zeros(12, dtype=torch.bool)))
        return p.clone(), valid.clone()

    def coverage(self, sample_ids):
        ids = list(sample_ids)
        present = [sid for sid in ids if sid in self.records]
        invalid = sum(not self.records[sid][1].any().item() for sid in present)
        validity = torch.stack([self.get(sid)[1] for sid in ids])
        return {"samples": len(ids), "present_records": len(present),
                "missing_records": len(ids) - len(present),
                "present_all_invalid": invalid,
                "any_valid_records": len(present) - invalid,
                "per_au": validity.float().mean(0).tolist(),
                "missing_fraction": float((~validity.any(1)).float().mean())}
