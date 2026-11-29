"""Ablation of the two real-world corrections, on real and template test sets.

    python -m src.eval_ablation

Configurations (both tracks): base, +urgency evidence rules, +department label-shift, +both.
Neither correction was tuned on these test sets (rules come from the annotation guide; label-shift
priors come from unlabelled posts with shrink/floor fixed a priori). Writes eval/ablation_results.csv.
"""

from __future__ import annotations

import csv
import os

from sklearn.metrics import accuracy_score, f1_score

from src.classify import classical, transformer
from src.config import DATA_DIR, DEPARTMENTS, EVAL_DIR, SPLITS_DIR, URGENCY_LEVELS
from src.io_utils import read_csv_rows, write_csv_rows
from src.privacy import scrub_pii

CONFIGS = [("base", "0", "0"), ("+urgency rules", "0", "1"),
           ("+department label-shift", "1", "0"), ("+both", "1", "1")]


def _real_rows() -> tuple[str, list[dict[str, str]]]:
    for name, path in [("real (human-labelled)", DATA_DIR / "real" / "test_real.csv"),
                       ("real (LLM-labelled)", DATA_DIR / "real" / "test_real_llm.csv")]:
        if path.exists():
            with open(path, encoding="utf-8-sig") as f:
                return name, [r for r in csv.DictReader(f) if r.get("department") and r.get("urgency")]
    return "", []


def main() -> None:
    sets = {"template test": read_csv_rows(SPLITS_DIR / "test.csv")}
    rname, rrows = _real_rows()
    if rrows:
        sets[rname] = rrows

    out = []
    print(f"{'config':<26}{'track':<13}{'set':<22}{'dept acc':>9}{'dept F1':>9}{'urg acc':>9}{'urg F1':>8}")
    for cfg, shift, rules in CONFIGS:
        os.environ["PRIOR_SHIFT"], os.environ["URGENCY_RULES"] = shift, rules
        for track, mod in [("classical", classical), ("transformer", transformer)]:
            for sname, rows in sets.items():
                preds = [mod.classify(scrub_pii(r["text_raw"])) for r in rows]
                yd, yu = [r["department"] for r in rows], [r["urgency"] for r in rows]
                pd_, pu = [p["department"] for p in preds], [p["urgency"] for p in preds]
                m = {"dept_acc": accuracy_score(yd, pd_),
                     "dept_f1": f1_score(yd, pd_, average="macro", labels=DEPARTMENTS, zero_division=0),
                     "urg_acc": accuracy_score(yu, pu),
                     "urg_f1": f1_score(yu, pu, average="macro", labels=URGENCY_LEVELS, zero_division=0)}
                out.append({"config": cfg, "track": track, "eval_set": sname, "n": len(rows),
                            **{k: f"{v:.4f}" for k, v in m.items()}})
                print(f"{cfg:<26}{track:<13}{sname:<22}{m['dept_acc']:>9.4f}{m['dept_f1']:>9.4f}"
                      f"{m['urg_acc']:>9.4f}{m['urg_f1']:>8.4f}")
    os.environ.pop("PRIOR_SHIFT"); os.environ.pop("URGENCY_RULES")
    write_csv_rows(EVAL_DIR / "ablation_results.csv", out,
                   ["config", "track", "eval_set", "n", "dept_acc", "dept_f1", "urg_acc", "urg_f1"])
    print("Wrote eval/ablation_results.csv")


if __name__ == "__main__":
    main()
