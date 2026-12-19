"""Extract both selected AU detectors and append normalized hybrid records."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

AU_IDS = (1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)
FIELDS = [
    "sample_id",
    *(f"au_{au}_intensity" for au in AU_IDS),
    *(f"au_{au}_valid" for au in AU_IDS),
]


def read(path):
    if not Path(path).exists():
        return {}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if list(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected hybrid cache schema: {path}")
        rows = list(reader)
    records = {row["sample_id"]: row for row in rows}
    if "" in records or len(records) != len(rows):
        raise ValueError(f"Duplicate or empty sample_id in {path}")
    return records


def write(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records[sample_id] for sample_id in sorted(records))
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--scale-stats", type=Path, required=True)
    parser.add_argument("--opengraph-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", default="train")
    args = parser.parse_args()

    scripts = Path(__file__).resolve().parent
    raw_dir = args.output.parent / "hybrid_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pyfeat = raw_dir / f"{args.split}_pyfeat.csv"
    opengraph = raw_dir / f"{args.split}_opengraphau.csv"
    merged = raw_dir / f"{args.split}_hybrid.csv"
    common = ["--manifest", str(args.manifest), "--split", args.split, "--device", args.device]
    subprocess.run(
        [sys.executable, str(scripts / "extract_au_prediction_cache.py"), "--detector", "pyfeat", "--output", str(pyfeat), *common],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(scripts / "extract_au_prediction_cache.py"),
            "--detector",
            "opengraphau",
            "--output",
            str(opengraph),
            "--opengraph-root",
            str(args.opengraph_root),
            "--checkpoint",
            str(args.checkpoint),
            *common,
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(scripts / "build_hybrid_au_cache.py"),
            "--pyfeat-cache",
            str(pyfeat),
            "--opengraph-cache",
            str(opengraph),
            "--selection",
            str(args.selection),
            "--scale-stats",
            str(args.scale_stats),
            "--output",
            str(merged),
        ],
        check=True,
    )
    if args.split == "test":
        if args.output.exists():
            raise ValueError(f"Refusing to overwrite existing test cache: {args.output}")
        os.replace(merged, args.output)
        os.replace(merged.with_suffix(".json"), args.output.with_suffix(".json"))
        return
    records = read(args.output)
    records.update(read(merged))
    write(args.output, records)


if __name__ == "__main__":
    main()
