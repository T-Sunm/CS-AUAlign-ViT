import torch

from au_coral.data.au_cache import AUCache


def test_coverage_distinguishes_absent_and_failed_records():
    cache = AUCache.__new__(AUCache)
    cache.records = {
        "ok": (torch.ones(12), torch.ones(12, dtype=torch.bool)),
        "failed": (torch.zeros(12), torch.zeros(12, dtype=torch.bool)),
    }
    report = cache.coverage(["ok", "failed", "absent"])
    assert report["samples"] == 3
    assert report["missing_records"] == 1
    assert report["present_all_invalid"] == 1
    assert report["any_valid_records"] == 1
