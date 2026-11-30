"""Measure the civic-relevance step (src/relevance.py) end to end through the pipeline.

    python -m src.eval_relevance

For both tracks, scores department / urgency accuracy with the relevance step OFF vs ON on:
  - the real test set (data/real/test_real_llm.csv, 300 posts, LLM-labelled)
  - the template test split (test.csv) and held-out val.csv (false "not civic" flags there are errors)
Writes eval/relevance_results.csv.
"""

from __future__ import annotations

import csv
import os

from sklearn.metrics import accuracy_score

from src.config import DATA_DIR, EVAL_DIR, SPLITS_DIR
from src.io_utils import read_csv_rows, write_csv_rows
from src.pipeline import triage


def _rows() -> dict[str, list[dict[str, str]]]:
    sets = {"template test": read_csv_rows(SPLITS_DIR / "test.csv"), "held-out val": read_csv_rows(SPLITS_DIR / "val.csv")}
    real = DATA_DIR / "real" / "test_real_llm.csv"
    if real.exists():
        with open(real, encoding="utf-8-sig") as f:
            sets["real (LLM-labelled)"] = [r for r in csv.DictReader(f) if r.get("department")]
    return sets


def main() -> None:
    out = []
    print(f"{'set':<22}{'track':<13}{'config':<22}{'dept acc':>9}{'urg acc':>9}{'flagged':>9}{'complaints lost':>17}")
    for sname, rows in _rows().items():
        gold_d, gold_u = [r["department"] for r in rows], [r["urgency"] for r in rows]
        for track in ("classical", "transformer"):
            for state, rel, disc in (("off", "0", "0"), ("relevance", "1", "0"), ("relevance+discussion", "1", "1")):
                os.environ["RELEVANCE"], os.environ["DISCUSSION_FILTER"] = rel, disc
                res = [triage(r["text_raw"], track=track) for r in rows]
                pd_, pu = [x["department"] for x in res], [x["urgency"] for x in res]
                removed = [rel == "1" and ((not x["civic_relevant"]) or x.get("civic_discussion")) for x in res]
                flagged = sum(removed)
                # a complaint is "lost" when the step forced it to Other although its gold department is not Other
                lost = sum(rm and g != "Other" for rm, g in zip(removed, gold_d))
                da, ua = accuracy_score(gold_d, pd_), accuracy_score(gold_u, pu)
                out.append({"eval_set": sname, "track": track, "config": state, "n": len(rows),
                            "dept_acc": f"{da:.4f}", "urg_acc": f"{ua:.4f}",
                            "flagged_other": flagged, "complaints_lost": lost})
                print(f"{sname:<22}{track:<13}{state:<22}{da:>9.4f}{ua:>9.4f}{flagged:>9}{lost:>17}")
    os.environ.pop("RELEVANCE"); os.environ.pop("DISCUSSION_FILTER")
    write_csv_rows(EVAL_DIR / "relevance_results.csv", out,
                   ["eval_set", "track", "config", "n", "dept_acc", "urg_acc", "flagged_other", "complaints_lost"])
    print("Wrote eval/relevance_results.csv")


if __name__ == "__main__":
    main()
