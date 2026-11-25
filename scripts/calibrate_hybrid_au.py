"""Calculate fixed q_c from normalized RAF-DB and ExpW train AU caches."""

import argparse
import csv
import json
import math
from pathlib import Path

AU_IDS = (1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)
AU_COLUMNS = tuple(f"au_{au}_intensity" for au in AU_IDS)
AU_VALID_COLUMNS = tuple(f"au_{au}_valid" for au in AU_IDS)


def means(path):
    totals = [0.0] * len(AU_IDS)
    count = 0
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", *AU_COLUMNS, *AU_VALID_COLUMNS}
        if required != set(reader.fieldnames or ()):
            raise ValueError(f"Unexpected hybrid cache schema: {path}")
        for row in reader:
            count += 1
            for index, (value_column, valid_column) in enumerate(
                zip(AU_COLUMNS, AU_VALID_COLUMNS)
            ):
                value = float(row[value_column])
                valid = row[valid_column] == "1"
                if row[valid_column] not in {"0", "1"} or not math.isfinite(value):
                    raise ValueError(f"Invalid hybrid record in {path}")
                if not 0 <= value <= 1 or (not valid and value != 0):
                    raise ValueError(f"Invalid hybrid value in {path}")
                totals[index] += value if valid else 0.0
    if not count:
        raise ValueError(f"Empty hybrid cache: {path}")
    return [value / count for value in totals], count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--target-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_mean, source_count = means(args.source_cache)
    target_mean, target_count = means(args.target_cache)
    q_c = [source * target for source, target in zip(source_mean, target_mean)]
    result = {
        "au_order": list(AU_IDS),
        "source_count": source_count,
        "target_count": target_count,
        "source_mean": source_mean,
        "target_mean": target_mean,
        "q_c": q_c,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
