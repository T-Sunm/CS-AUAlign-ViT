"""Seed current ExpW test detector caches from existing predictions, without inference."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--existing", type=Path, default=Path("runs/diagnostics/au-expression-transfer/full-train"))
    parser.add_argument("--output", type=Path, default=Path("runs/au_cache/hybrid/hybrid_raw"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    ids = {row["sample_id"] for row in rows if row["split"] == "test" and row["usable"]}
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"test_samples": len(ids)}
    for detector, suffix in (("pyfeat", "pyfeat_xgb"), ("opengraphau", "opengraphau_r50_s1")):
        output = args.output / f"test_{detector}.csv"
        if output.exists():
            raise ValueError(f"Refusing to overwrite {output}; extractor can resume it directly")
        records, fields = {}, None
        for name in (f"expw_{suffix}.csv", f"expw_test_{suffix}.csv"):
            with (args.existing / name).open(newline="") as stream:
                reader = csv.DictReader(stream)
                if fields is not None and fields != reader.fieldnames:
                    raise ValueError("Detector CSV schemas differ")
                fields = reader.fieldnames
                for row in reader:
                    sid = row["sample_id"]
                    if sid in ids and (sid not in records or records[sid]["status"] != "success"):
                        records[sid] = row
        with output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records[sid] for sid in sorted(records))
        report[detector] = {"present": len(records), "missing": len(ids - records.keys()),
                            "failed": sum(r["status"] != "success" for r in records.values())}
    (args.output / "preparation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
