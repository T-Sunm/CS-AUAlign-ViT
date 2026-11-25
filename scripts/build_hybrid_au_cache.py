"""Merge Py-Feat and OpenGraphAU predictions into the fixed 12-AU cache."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

AU_IDS = (1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)
AU_COLUMNS = tuple(f"au_{au}_intensity" for au in AU_IDS)
AU_VALID_COLUMNS = tuple(f"au_{au}_valid" for au in AU_IDS)


def read_rows(path):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or "sample_id" not in (reader.fieldnames or ()):
        raise ValueError(f"Invalid AU cache: {path}")
    records = {row["sample_id"]: row for row in rows}
    if "" in records or len(records) != len(rows):
        raise ValueError(f"Duplicate or empty sample_id in {path}")
    return records


def read_table(path):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader)


def read_selection(path):
    rows = read_table(path)
    by_au = {row["au"]: row["selected_detector"] for row in rows}
    expected = {f"AU{au}" for au in AU_IDS}
    if len(rows) != len(by_au) or set(by_au) != expected:
        raise ValueError("Detector selection must contain exactly the 12 required AUs")
    allowed = {"Py-Feat", "OpenGraphAU-R50-S1"}
    if not set(by_au.values()) <= allowed:
        raise ValueError("Detector selection contains an unsupported detector")
    return by_au


def read_scales(path, selection):
    rows = read_table(path)
    scales = {}
    for row in rows:
        au = row["au"]
        if au not in selection:
            continue
        if row["selected_detector"] != selection[au]:
            raise ValueError(f"Scale detector differs from selection for {au}")
        q01, q99 = float(row["q01"]), float(row["q99"])
        if not math.isfinite(q01) or not math.isfinite(q99) or q99 <= q01:
            raise ValueError(f"Invalid RAF train scale for {au}")
        scales[au] = (q01, q99)
    selected_rows = [row for row in rows if row["au"] in selection]
    if len(selected_rows) != len(scales) or set(scales) != set(selection):
        raise ValueError("Scale table does not contain every selected AU")
    return scales


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_cache(output, records):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["sample_id", *AU_COLUMNS, *AU_VALID_COLUMNS]
        )
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, output)


def build_records(pyfeat, opengraph, selection, scales):
    if set(pyfeat) != set(opengraph):
        raise ValueError("Detector caches must contain the same sample IDs")
    output_rows = []
    valid_counts = dict.fromkeys((f"AU{au}" for au in AU_IDS), 0)
    for sample_id in sorted(pyfeat):
        values, validity = {}, {}
        for au_id, value_column, valid_column in zip(
            AU_IDS, AU_COLUMNS, AU_VALID_COLUMNS
        ):
            au = f"AU{au_id}"
            source = (
                pyfeat[sample_id]
                if selection[au] == "Py-Feat"
                else opengraph[sample_id]
            )
            valid = source.get("status") == "success" and source.get(au, "") != ""
            value = 0.0
            if valid:
                raw = float(source[au])
                valid = math.isfinite(raw)
                if valid:
                    q01, q99 = scales[au]
                    value = min(1.0, max(0.0, (raw - q01) / (q99 - q01)))
            values[value_column] = value if valid else 0.0
            validity[valid_column] = int(valid)
            valid_counts[au] += int(valid)
        output_rows.append({"sample_id": sample_id, **values, **validity})
    return output_rows, valid_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyfeat-cache", type=Path, required=True)
    parser.add_argument("--opengraph-cache", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--scale-stats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pyfeat = read_rows(args.pyfeat_cache)
    opengraph = read_rows(args.opengraph_cache)
    selection = read_selection(args.selection)
    scales = read_scales(args.scale_stats, selection)
    output_rows, valid_counts = build_records(pyfeat, opengraph, selection, scales)

    write_cache(args.output, output_rows)
    metadata = {
        "schema_version": 1,
        "au_order": list(AU_IDS),
        "records": len(output_rows),
        "valid_counts": valid_counts,
        "selection": selection,
        "scales": {au: {"q01": values[0], "q99": values[1]} for au, values in scales.items()},
        "inputs": {
            "pyfeat_sha256": sha256(args.pyfeat_cache),
            "opengraph_sha256": sha256(args.opengraph_cache),
            "selection_sha256": sha256(args.selection),
            "scale_stats_sha256": sha256(args.scale_stats),
        },
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
