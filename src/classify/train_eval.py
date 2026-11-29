"""Train and evaluate classical vs transformer classification on test.csv."""

from __future__ import annotations

import argparse
import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.classify import classical, transformer
from src.config import DEPARTMENTS, EVAL_DIR, FIGURES_DIR, SPLITS_DIR, URGENCY_LEVELS, set_seed
from src.io_utils import read_csv_rows


def _save_cm(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    title: str,
    out_path: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _collect_failures(
    rows: list[dict[str, str]],
    y_true: list[str],
    y_pred: list[str],
    limit: int = 8,
) -> list[dict[str, str]]:
    failures: list[dict[str, str]] = []
    for r, t, p in zip(rows, y_true, y_pred):
        if t != p:
            failures.append(
                {
                    "post_id": r["post_id"],
                    "text_raw": r["text_raw"],
                    "true": t,
                    "pred": p,
                }
            )
            if len(failures) >= limit:
                break
    return failures


def run_train_eval(small: bool = False, train_file: str = "train.csv") -> dict[str, Any]:
    set_seed()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    path = SPLITS_DIR / train_file          # absolute paths are kept as-is by pathlib
    train_rows = read_csv_rows(path)
    print(f"Training on {path.name}: {len(train_rows)} rows")
    val_rows = read_csv_rows(SPLITS_DIR / "val.csv")
    test_rows = read_csv_rows(SPLITS_DIR / "test.csv")

    cls_bundle = classical.train_classical_classifiers(train_rows, val_rows)
    trn_bundle = transformer.train_transformer_classifiers(train_rows, val_rows, small=small)

    y_dept_true = [r["department"] for r in test_rows]
    y_urg_true = [r["urgency"] for r in test_rows]

    metrics: dict[str, dict[str, float]] = {}
    failures: dict[str, list[dict[str, str]]] = {}

    for track_name, mod in [("classical", classical), ("transformer", transformer)]:
        preds = [mod.classify(r["text_raw"]) for r in test_rows]
        y_dept_pred = [p["department"] for p in preds]
        y_urg_pred = [p["urgency"] for p in preds]

        dept_acc = round(float(accuracy_score(y_dept_true, y_dept_pred)), 4)
        dept_f1 = round(float(f1_score(y_dept_true, y_dept_pred, average="macro")), 4)
        urg_acc = round(float(accuracy_score(y_urg_true, y_urg_pred)), 4)
        urg_f1 = round(float(f1_score(y_urg_true, y_urg_pred, average="macro")), 4)

        metrics[f"{track_name}_department"] = {"accuracy": dept_acc, "macro_f1": dept_f1}
        metrics[f"{track_name}_urgency"] = {"accuracy": urg_acc, "macro_f1": urg_f1}

        _save_cm(
            y_dept_true,
            y_dept_pred,
            DEPARTMENTS,
            f"Department CM ({track_name})",
            str(FIGURES_DIR / f"cm_{track_name}_department.png"),
        )
        _save_cm(
            y_urg_true,
            y_urg_pred,
            URGENCY_LEVELS,
            f"Urgency CM ({track_name})",
            str(FIGURES_DIR / f"cm_{track_name}_urgency.png"),
        )

        failures[f"{track_name}_department"] = _collect_failures(test_rows, y_dept_true, y_dept_pred)
        failures[f"{track_name}_urgency"] = _collect_failures(test_rows, y_urg_true, y_urg_pred)

        print(
            f"Classification [{track_name}] "
            f"Dept(acc={dept_acc:.4f}, macro_f1={dept_f1:.4f}) | "
            f"Urg(acc={urg_acc:.4f}, macro_f1={urg_f1:.4f})"
        )

    with open(EVAL_DIR / "failure_examples.json", "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2, ensure_ascii=False)

    print(
        f"Classical val selection: dept={cls_bundle['dept_model_name']} "
        f"(val_f1={cls_bundle['dept_val_f1']}), "
        f"urg={cls_bundle['urg_model_name']} (val_f1={cls_bundle['urg_val_f1']})"
    )
    print(
        f"Transformer val_f1: dept={trn_bundle['dept_val_f1']}, urg={trn_bundle['urg_val_f1']}"
    )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--train-file", default=None,
                        help="File in data/splits/ (or absolute path); default: src/config.py:default_train_file()")
    args = parser.parse_args()
    from src.config import default_train_file
    run_train_eval(small=args.small, train_file=args.train_file or str(default_train_file()))
