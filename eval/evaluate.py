"""Unified evaluation script: runs classical vs transformer for all 4 core tasks
and writes eval/results.csv.
"""

from __future__ import annotations

import argparse

from src.classify.train_eval import run_train_eval as run_classify_eval
from src.config import SPLITS_DIR
from src.config import EVAL_DIR, set_seed
from src.dedupe.eval_dedupe import run_eval as run_dedupe_eval
from src.extract.eval_extract import run_eval as run_extract_eval
from src.io_utils import write_csv_rows
from src.normalise.eval_norm import run_eval as run_norm_eval


def main(small: bool = False) -> None:
    set_seed()
    rows: list[dict[str, object]] = []

    print("=== 1. Normalisation (Word-level LID) ===")
    norm_res = run_norm_eval(small=small)
    rows.append(
        {
            "task": "Normalisation (LID)",
            "metric": "Word Accuracy",
            "classical": norm_res["classical"],
            "transformer": norm_res["transformer"],
            "notes": "100-post val LID set",
        }
    )

    print("\n=== 2. Extraction (Entity Spans) ===")
    ext_res = run_extract_eval(small=small)
    for m in ("precision", "recall", "f1"):
        rows.append(
            {
                "task": f"Extraction ({m.capitalize()})",
                "metric": f"Span {m.capitalize()}",
                "classical": ext_res["classical"][m],
                "transformer": ext_res["transformer"][m],
                "notes": "BIO-tagged eval split (LOCATION, LANDMARK, ISSUE)",
            }
        )

    print("\n=== 3. Classification (Department & Urgency) ===")
    # Train on the augmented set when it exists (same file the shipped models use).
    train_file = "train_aug.csv" if (SPLITS_DIR / "train_aug.csv").exists() else "train.csv"
    clf_res = run_classify_eval(small=small, train_file=train_file)
    for target in ("department", "urgency"):
        for m in ("accuracy", "macro_f1"):
            rows.append(
                {
                    "task": f"Classification ({target.capitalize()})",
                    "metric": "Accuracy" if m == "accuracy" else "Macro-F1",
                    "classical": clf_res[f"classical_{target}"][m],
                    "transformer": clf_res[f"transformer_{target}"][m],
                    "notes": "150-post held-out test split",
                }
            )

    print("\n=== 4. Duplicate Grouping ===")
    ded_res = run_dedupe_eval(small=small)
    for m in ("precision", "recall", "f1"):
        rows.append(
            {
                "task": f"Duplicate Grouping ({m.capitalize()})",
                "metric": f"Pairwise {m.capitalize()}",
                "classical": ded_res["classical"][m],
                "transformer": ded_res["transformer"][m],
                "notes": (f"th_cls={ded_res['classical']['threshold']}, "
                          f"th_trn={ded_res['transformer']['threshold']} (tuned on train); "
                          f"{ded_res['classical']['n_posts']} held-out val+test posts, "
                          f"{ded_res['classical']['gold_pairs']} gold pairs; predicted metadata"),
            }
        )

    out_path = EVAL_DIR / "results.csv"
    write_csv_rows(
        out_path,
        rows,
        ["task", "metric", "classical", "transformer", "notes"],
    )
    print(f"\nSaved unified results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    main(small=args.small)
