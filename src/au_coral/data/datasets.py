"""Role-specific manifest loading without target labels in adaptation."""
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .manifests import CLASSES

class FaceDataset(Dataset):
    def __init__(self, manifest, role, transform):
        if role not in {"source_train", "target_adaptation", "target_features", "evaluation"}:
            raise ValueError("Unknown dataset role")
        self.role, self.transform = role, transform
        manifest = Path(manifest).resolve()
        with manifest.open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if not rows or len({row["dataset"] for row in rows}) != 1:
            raise ValueError("Expected one nonempty dataset per manifest")
        dataset = rows[0]["dataset"]
        if dataset not in {"raf_db", "expw"}:
            raise ValueError("Unknown dataset")
        if role == "source_train" and dataset != "raf_db":
            raise ValueError("Source training requires RAF-DB")
        if role in {"target_adaptation", "target_features"} and dataset != "expw":
            raise ValueError("Target adaptation requires ExpW")
        seen, groups = set(), {}
        self.samples = []
        split = "test" if role == "evaluation" else "train"
        for row in rows:
            sid = row["sample_id"]
            if not sid or sid in seen:
                raise ValueError("Missing or duplicate sample ID")
            seen.add(sid)
            if row["split"] not in {"train", "validation", "test"}:
                raise ValueError("Unknown split")
            label = row["label"]
            if type(label) is not int or not 0 <= label < 7 or row["class_name"] != CLASSES[label]:
                raise ValueError("Invalid class mapping")
            group = row["group_id"]
            if group in groups and groups[group] != row["split"]:
                raise ValueError("Content group crosses splits")
            groups[group] = row["split"]
            if row["split"] != split or not row["usable"]:
                continue
            crop = (manifest.parent / row["processed_path"]).resolve()
            if not crop.is_relative_to(manifest.parent):
                raise ValueError("Crop path escapes manifest directory")
            sample = {"sample_id": sid, "processed_path": crop}
            if role not in {"target_adaptation", "target_features"}:
                sample["label"] = label
            self.samples.append(sample)
        if not self.samples:
            raise ValueError("No usable samples for requested role")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample["processed_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, sample.get("label", sample["sample_id"])
