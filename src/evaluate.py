"""Evaluate a trained model: 4-class metrics, 3-stage metrics and error cases."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src import config, data, fusion


def collect_predictions(model, ds, max_batches=None, keep_images=False):
    y_true, probs, images = [], [], []
    for index, (batch_images, batch_labels) in enumerate(ds):
        if max_batches is not None and index >= max_batches:
            break
        probs.append(model.predict(batch_images, verbose=0))
        y_true.extend(batch_labels.numpy().tolist())
        if keep_images:
            images.append(batch_images.numpy().astype("uint8"))

    return (
        np.asarray(y_true),
        np.concatenate(probs) if probs else np.empty((0, len(config.CLASS_NAMES))),
        np.concatenate(images) if keep_images and images else None,
    )


def plot_confusion(y_true, y_pred, labels, title, output_path, normalize=True):
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    if normalize:
        with np.errstate(invalid="ignore", divide="ignore"):
            matrix = matrix / matrix.sum(axis=1, keepdims=True)
        matrix = np.nan_to_num(matrix)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax,
        annot_kws={"size": 9},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def summarize(y_true, y_pred, labels):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(labels)), average=None, zero_division=0
    )
    per_class = [
        {
            "class": labels[i],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(len(labels))
    ]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=support)) if support.sum() else 0.0,
        "per_class": per_class,
        "classification_report": classification_report(
            y_true, y_pred, target_names=labels, output_dict=True, zero_division=0
        ),
    }


def confused_pairs(y_true, y_pred, class_names, top=5):
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    rows = []
    for i, actual in enumerate(class_names):
        total = matrix[i].sum()
        for j, predicted in enumerate(class_names):
            if i == j or matrix[i, j] == 0:
                continue
            rows.append(
                {
                    "actual": actual,
                    "predicted": predicted,
                    "count": int(matrix[i, j]),
                    "share": float(matrix[i, j] / total) if total else 0.0,
                }
            )
    rows.sort(key=lambda row: row["count"], reverse=True)
    return rows[:top]


def plot_error_examples(images, y_true, y_pred, class_names, output_path, max_items=12, seed=0):
    if images is None:
        raise ValueError("collect_predictions(..., keep_images=True) is required")

    wrong = np.flatnonzero(y_true != y_pred)
    if wrong.size == 0:
        return None

    rng = np.random.default_rng(seed)
    chosen = rng.choice(wrong, size=min(max_items, wrong.size), replace=False)
    cols = 4
    rows = int(np.ceil(len(chosen) / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, index in zip(axes, chosen):
        ax.imshow(images[index])
        ax.set_title(
            f"true: {class_names[y_true[index]]}\npred: {class_names[y_pred[index]]}",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def _write_per_class_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_model(model_path, max_batches=None, verbose=True):
    model = tf.keras.models.load_model(model_path)
    _, _, test_ds, class_names = data.load_datasets()
    test_ds = data.prepare(test_ds)

    y_true, probs, _ = collect_predictions(model, test_ds, max_batches=max_batches)
    y_pred = probs.argmax(axis=1)

    results = summarize(y_true, y_pred, class_names)
    stage_true = fusion.indices_to_stages(y_true, class_names)
    stage_pred = fusion.indices_to_stages(y_pred, class_names)
    stage_results = summarize(stage_true, stage_pred, config.STAGES)

    name = Path(model_path).stem
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion(
        y_true,
        y_pred,
        class_names,
        f"{name} - 4-class confusion matrix",
        config.FIGURES_DIR / f"{name}_cm4.png",
    )
    plot_confusion(
        stage_true,
        stage_pred,
        config.STAGES,
        f"{name} - 3-stage confusion matrix",
        config.FIGURES_DIR / f"{name}_cm3.png",
    )

    payload = {
        "model": name,
        "num_test_images": int(len(y_true)),
        "four_class": results,
        "three_stage": stage_results,
    }
    (config.REPORTS_DIR / f"metrics_{name}.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    _write_per_class_csv(config.REPORTS_DIR / f"per_class_{name}.csv", results["per_class"])
    _write_per_class_csv(
        config.REPORTS_DIR / f"per_stage_{name}.csv", stage_results["per_class"]
    )

    if verbose:
        print(f"Model: {name} | test images: {len(y_true)}")
        print(
            f"4-class accuracy: {results['accuracy']:.4f} | "
            f"macro F1: {results['macro_f1']:.4f}"
        )
        for row in results["per_class"]:
            print(
                f"  {row['class']:<8} P={row['precision']:.3f} "
                f"R={row['recall']:.3f} F1={row['f1']:.3f} n={row['support']}"
            )
        print(
            f"3-stage accuracy: {stage_results['accuracy']:.4f} | "
            f"macro F1: {stage_results['macro_f1']:.4f}"
        )

    return payload


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=config.MODELS_DIR / "mobilenetv2.keras")
    parser.add_argument("--max-batches", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    evaluate_model(args.model, max_batches=args.max_batches)


if __name__ == "__main__":
    main()
