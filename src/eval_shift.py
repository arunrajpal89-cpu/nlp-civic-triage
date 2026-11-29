"""Distribution-shift experiment: are template-trained models robust to differently written posts?

    python -m src.eval_shift

Trains both classification tracks on the ORIGINAL template data (train.csv only), then scores them on
  (a) the template test split (test.csv)             - same distribution as training
  (b) the 300 LLM-written varied posts (data/augment) - different wording, lengths, Kannada script
Shipped models are backed up first and restored afterwards, so nothing in models/ changes.
Writes eval/shift_results.csv.
"""

from __future__ import annotations

import csv
import os
import glob
import shutil
import tempfile
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from src.classify import classical, transformer
from src.config import DATA_DIR, DEPARTMENTS, EVAL_DIR, MODELS_DIR, SPLITS_DIR, URGENCY_LEVELS, set_seed
from src.io_utils import read_csv_rows, write_csv_rows

MODEL_FILES = [classical.CLASSICAL_CLF_PATH, transformer.TRANSFORMER_CLF_PATH]


def _scores(mod, rows: list[dict[str, str]]) -> dict[str, float]:
    preds = [mod.classify(r["text_raw"]) for r in rows]
    yd, yu = [r["department"] for r in rows], [r["urgency"] for r in rows]
    pd_, pu = [p["department"] for p in preds], [p["urgency"] for p in preds]
    return {
        "dept_acc": accuracy_score(yd, pd_),
        "dept_f1": f1_score(yd, pd_, average="macro", labels=DEPARTMENTS, zero_division=0),
        "urg_acc": accuracy_score(yu, pu),
        "urg_f1": f1_score(yu, pu, average="macro", labels=URGENCY_LEVELS, zero_division=0),
    }


def main() -> None:
    # Measures the MODELS' robustness, so post-processing (urgency rules, label-shift) is switched off.
    os.environ["URGENCY_RULES"], os.environ["PRIOR_SHIFT"] = "0", "0"
    set_seed()
    varied = [r for f in sorted(glob.glob(str(DATA_DIR / "augment" / "aug_b*.csv")))
              for r in csv.DictReader(open(f, encoding="utf-8-sig"))]
    if not varied:
        raise SystemExit("No data/augment/aug_b*.csv found.")
    train = read_csv_rows(SPLITS_DIR / "train.csv")
    val = read_csv_rows(SPLITS_DIR / "val.csv")
    test = read_csv_rows(SPLITS_DIR / "test.csv")

    backup = Path(tempfile.mkdtemp())
    saved = [p for p in MODEL_FILES if p.exists()]
    for p in saved:
        shutil.copy2(p, backup / p.name)
    try:
        classical.train_classical_classifiers(train, val)
        transformer.train_transformer_classifiers(train, val)
        classical._CLF_CACHE = None
        transformer._TRANS_CACHE = None
        res = {name: {"template": _scores(mod, test), "varied": _scores(mod, varied)}
               for name, mod in [("classical", classical), ("transformer", transformer)]}
    finally:
        for p in saved:
            shutil.copy2(backup / p.name, p)
        shutil.rmtree(backup, ignore_errors=True)
        classical._CLF_CACHE = None
        transformer._TRANS_CACHE = None

    rows = []
    labels = {"dept_acc": "Department accuracy", "dept_f1": "Department macro-F1",
              "urg_acc": "Urgency accuracy", "urg_f1": "Urgency macro-F1"}
    print(f"{'Metric (trained on templates only)':<40}{'track':<13}{'template test':>14}{'varied posts':>14}")
    for name in ("classical", "transformer"):
        for k, lab in labels.items():
            t, v = res[name]["template"][k], res[name]["varied"][k]
            rows.append({"track": name, "metric": lab, "template_test": f"{t:.4f}",
                         "varied_posts": f"{v:.4f}", "drop": f"{t - v:.4f}",
                         "notes": f"train=train.csv (700 template posts); template={len(test)}; varied={len(varied)}"})
            print(f"{lab:<40}{name:<13}{t:>14.4f}{v:>14.4f}")
    write_csv_rows(EVAL_DIR / "shift_results.csv", rows,
                   ["track", "metric", "template_test", "varied_posts", "drop", "notes"])
    print("Wrote eval/shift_results.csv (shipped models restored)")


if __name__ == "__main__":
    main()
