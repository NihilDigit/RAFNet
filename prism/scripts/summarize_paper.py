"""Summarize saved NCST predictions using the paper's three F1 definitions."""
import argparse
import csv
from pathlib import Path

import numpy as np

CLASSES = ["Bowing Head", "Listening", "Reading/Writing", "Null", "Using Phone"]
MODELS = ["grouprec_only", "convnext", "hrnet_gated", "mlp", "cross_attention",
          "gated", "spatial", "vit_finetuned", "eduyolo_adapted"]


def scores(labels, logits, dataset="ncst"):
    pred = logits.argmax(1)
    matrix = np.bincount(labels.astype(int) * 5 + pred, minlength=25).reshape(5, 5)

    def f1(cm):
        denominator = cm.sum(0) + cm.sum(1)
        return np.divide(2 * cm.diagonal(), denominator,
                         out=np.zeros(5), where=denominator > 0) * 100

    all_classes = f1(matrix)
    if dataset == "scb3u":
        return np.r_[all_classes.mean(), all_classes]
    # Remove true Null instances, not target instances predicted as Null.
    matrix[3] = 0
    targets = [0, 1, 2, 4]
    return np.r_[f1(matrix)[targets].mean(), all_classes[targets].mean(),
                 all_classes.mean(), all_classes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("results/paper_predictions"))
    parser.add_argument("--output", type=Path, default=Path("results/paper_tables"))
    parser.add_argument("--dataset", choices=["ncst", "scb3u"], default="ncst")
    parser.add_argument("--models", help="Comma-separated model prefixes; default: main comparison")
    args = parser.parse_args()
    main_rows, class_rows = [], []
    models = args.models.split(',') if args.models else MODELS
    if args.dataset == "scb3u" and not args.models:
        models = sorted({p.stem.rsplit('_seed', 1)[0] for p in args.predictions.glob('*_seed*.npz')})
    classes = CLASSES if args.dataset == "ncst" else [
        "Reading", "Writing", "Using Phone", "Bowing Head", "Leaning over the table"]
    offset = 3 if args.dataset == "ncst" else 1
    for model in models:
        values = []
        for path in sorted(args.predictions.glob(f"{model}_seed*.npz")):
            with np.load(path, allow_pickle=False) as data:
                values.append(scores(data["labels"], data["logits"], args.dataset))
        if not values:
            continue
        values = np.asarray(values)
        means, deviations = values.mean(0), values.std(0, ddof=0)
        main_rows.append([model, len(values), *[
            v for i in range(offset) for v in (means[i], deviations[i] if len(values) > 1 else "")
        ]])
        for i, name in enumerate(classes):
            class_rows.append([model, name, means[i+offset],
                               deviations[i+offset] if len(values) > 1 else ""])
    if not main_rows:
        parser.error(f"No model_seed*.npz prediction files found in {args.predictions}")
    args.output.mkdir(parents=True, exist_ok=True)
    header = ["model", "seeds", "F4", "F4_sd", "F4_all", "F4_all_sd", "F5", "F5_sd"] if offset == 3 else ["model", "seeds", "F5", "F5_sd"]
    for name, header, rows in [
        ("main.csv", header, main_rows),
        ("per_class.csv", ["model", "class", "F1", "F1_sd"], class_rows),
    ]:
        with (args.output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    print(f"Summarized {sum(row[1] for row in main_rows)} runs into {args.output}")


if __name__ == "__main__":
    main()
