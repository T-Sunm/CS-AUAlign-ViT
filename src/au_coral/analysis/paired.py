"""Paired transitions and margins; all comparisons align by sample ID."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..data.manifests import CLASSES


def compare(before, after):
    ids = before["ids"].tolist()
    other = after["ids"].tolist()
    if len(set(ids)) != len(ids) or len(set(other)) != len(other) or set(ids) != set(other):
        raise ValueError("Expected identical sets of unique sample IDs")
    index = {value: i for i, value in enumerate(other)}
    order = [index[value] for value in ids]
    labels = before["labels"]
    if not np.array_equal(labels, after["labels"][order]):
        raise ValueError("Labels differ for the same IDs")
    old, new = before["logits"].argmax(1), after["logits"][order].argmax(1)
    result = {}
    for name, mask, columns, eligible in (
        ("corrected", (old != labels) & (new == labels), old, old != labels),
        ("harmed", (old == labels) & (new != labels), new, old == labels),
    ):
        counts = np.zeros((7, 7), dtype=int)
        np.add.at(counts, (labels[mask], columns[mask]), 1)
        support = np.bincount(labels[eligible], minlength=7)
        rates = np.divide(counts, support[:, None], out=np.full((7, 7), np.nan),
                          where=support[:, None] > 0)
        result[name] = (counts, rates)
    return order, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--classes", nargs=2, choices=CLASSES, default=("sadness", "neutral"))
    args = parser.parse_args()
    before = np.load(args.before / "predictions.npz", allow_pickle=False)
    after = np.load(args.after / "predictions.npz", allow_pickle=False)
    order, transitions = compare(before, after)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory must be empty")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {key: int(value[0].sum()) for key, value in transitions.items()}
    report["delta_accuracy"] = (report["corrected"] - report["harmed"]) / len(order)
    old_metrics = json.loads((args.before / "metrics.json").read_text())
    new_metrics = json.loads((args.after / "metrics.json").read_text())
    report["delta_macro_f1"] = new_metrics["macro_f1"] - old_metrics["macro_f1"]
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2))
    import matplotlib.pyplot as plt

    for name, (counts, rates) in transitions.items():
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.imshow(counts, cmap="Blues")
        for i in range(7):
            for j in range(7):
                suffix = "" if np.isnan(rates[i, j]) else f"\n{rates[i, j]:.1%}"
                ax.text(j, i, f"{counts[i, j]}{suffix}", ha="center", va="center")
        ax.set(xticks=range(7), yticks=range(7), xticklabels=CLASSES,
               yticklabels=CLASSES, ylabel="True class", title=name,
               xlabel="Old wrong class" if name == "corrected" else "New wrong class")
        fig.tight_layout()
        fig.savefig(args.output / f"{name}.png", dpi=160)
        plt.close(fig)
    a, b = map(CLASSES.index, args.classes)
    old_margin = before["logits"][:, a] - before["logits"][:, b]
    new_margin = after["logits"][order, a] - after["logits"][order, b]
    np.savez_compressed(args.output / "margins.npz", ids=before["ids"],
                        labels=before["labels"], before=old_margin, after=new_margin)
    fig, ax = plt.subplots()
    selected = before["labels"] == a
    ax.scatter(old_margin[selected], new_margin[selected], s=5, alpha=.3)
    ax.axhline(0, color="gray")
    ax.axvline(0, color="gray")
    ax.set(xlabel="Margin before", ylabel="Margin after", title=" - ".join(args.classes))
    fig.tight_layout()
    fig.savefig(args.output / "margin.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
