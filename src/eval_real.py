"""Score both tracks on the hand-labelled REAL test set, and compute real inter-annotator kappa.

    python -m src.eval_real                       # uses data/real/test_real.csv
    python -m src.eval_real --file data/real/x.csv

Gold labels = the human's `department` / `urgency` columns.
Kappa      = annotator_1 vs annotator_2 ("Department|Urgency"), on rows where both are filled.

Writes:
    eval/results_real.csv            metric table (classical vs transformer) + kappa
    eval/predictions_real.csv        per-row predictions for failure analysis
    eval/failure_examples_real.json  wrong predictions (pick 5 for the report)
    eval/figures/cm_real_*.png       confusion matrices
"""

from __future__ import annotations

import argparse
import csv
import json
import traceback
from pathlib import Path

from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from src.classify import classical as cls_clf
from src.classify import transformer as trn_clf
from src.classify.train_eval import _save_cm
from src.config import DATA_DIR, DEPARTMENTS, EVAL_DIR, FIGURES_DIR, URGENCY_LEVELS, set_seed
from src.extract import classical as cls_ext
from src.extract import transformer as trn_ext
from src.io_utils import write_csv_rows
from src.privacy import scrub_pii
from src.validity import check_validity

TRACKS = {"classical": (cls_clf, cls_ext), "transformer": (trn_clf, trn_ext)}


def _read(path: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{(k or "").strip(): (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(f)]


def _split_label(s: str) -> tuple[str, str] | None:
    parts = [p.strip() for p in s.split("|")]
    if len(parts) == 2 and parts[0] in DEPARTMENTS and parts[1] in URGENCY_LEVELS:
        return parts[0], parts[1]
    return None


def kappa(rows: list[dict[str, str]]) -> dict[str, float | int]:
    pairs = [(_split_label(r.get("annotator_1", "")), _split_label(r.get("annotator_2", "")))
             for r in rows]
    pairs = [(a, b) for a, b in pairs if a and b]
    if len(pairs) < 10:
        return {"n": len(pairs)}
    return {
        "n": len(pairs),
        "department": round(float(cohen_kappa_score([a[0] for a, _ in pairs],
                                                    [b[0] for _, b in pairs])), 4),
        "urgency": round(float(cohen_kappa_score([a[1] for a, _ in pairs],
                                                 [b[1] for _, b in pairs])), 4),
    }


def _loc_match(gold: str, pred: str) -> bool:
    g, p = gold.lower().strip(), (pred or "").lower().strip()
    if not g:
        return p in ("", "unknown")      # correctly found no location
    return bool(p) and (g in p or p in g)


def main(path: str) -> None:
    set_seed()
    llm_gold = "llm" in Path(path).stem.lower()
    tag = "REAL (LLM-labelled)" if llm_gold else "REAL"
    suffix = "_llm" if llm_gold else ""
    rows = [r for r in _read(path) if r.get("department") in DEPARTMENTS
            and r.get("urgency") in URGENCY_LEVELS and r.get("text_raw")]
    if not rows:
        raise SystemExit("No rows with valid human department/urgency labels - label the file first.")
    texts = [scrub_pii(r["text_raw"]) for r in rows]
    y_dept = [r["department"] for r in rows]
    y_urg = [r["urgency"] for r in rows]
    print(f"Scoring {len(rows)} labelled real posts from {path}")

    table: list[dict[str, object]] = []
    per_row = [{"post_id": r["post_id"], "text_raw": t, "gold_department": r["department"],
                "gold_urgency": r["urgency"], "gold_location": r.get("location", "")}
               for r, t in zip(rows, texts)]
    failures: dict[str, list[dict[str, str]]] = {}
    results: dict[str, dict[str, float | str]] = {}
    # Validity gate (track-independent): flagged posts are treated as "Other" in the gated metric.
    gate_flags = [check_validity(t)["status"] != "ok" for t in texts]

    for name, (clf_mod, ext_mod) in TRACKS.items():
        try:
            preds = [clf_mod.classify(t) for t in texts]
        except Exception as e:
            traceback.print_exc()
            print(f"[{name}] classification unavailable: {e!r}")
            continue
        pd_, pu = [p["department"] for p in preds], [p["urgency"] for p in preds]
        civic = [i for i, d in enumerate(y_dept) if d != "Other"]
        gated = ["Other" if flagged else d for d, flagged in zip(pd_, gate_flags)]
        res: dict[str, float | str] = {
            "dept_acc": accuracy_score(y_dept, pd_),
            "dept_f1": f1_score(y_dept, pd_, average="macro", labels=DEPARTMENTS, zero_division=0),
            "dept_acc_civic": accuracy_score([y_dept[i] for i in civic], [pd_[i] for i in civic]),
            "dept_acc_gated": accuracy_score(y_dept, gated),
            "urg_acc": accuracy_score(y_urg, pu),
            "urg_f1": f1_score(y_urg, pu, average="macro", labels=URGENCY_LEVELS, zero_division=0),
        }
        try:
            locs = [ext_mod.extract(t).get("location", "") for t in texts]
            if any(r.get("location", "").strip() for r in rows):  # skip if locations not annotated
                res["loc_acc"] = sum(_loc_match(r.get("location", ""), p)
                                     for r, p in zip(rows, locs)) / len(rows)
        except Exception as e:
            print(f"[{name}] extraction unavailable: {e!r}")
            locs = [""] * len(rows)
        results[name] = res
        for row, d, u, l in zip(per_row, pd_, pu, locs):
            row.update({f"{name}_department": d, f"{name}_urgency": u, f"{name}_location": l})
        _save_cm(y_dept, pd_, DEPARTMENTS, f"Department CM real ({name})",
                 str(FIGURES_DIR / f"cm_real{suffix}_{name}_department.png"))
        _save_cm(y_urg, pu, URGENCY_LEVELS, f"Urgency CM real ({name})",
                 str(FIGURES_DIR / f"cm_real{suffix}_{name}_urgency.png"))
        failures[name] = [
            {"post_id": r["post_id"], "text": t, "gold": f"{gd}|{gu}", "pred": f"{d}|{u}"}
            for r, t, gd, gu, d, u in zip(rows, texts, y_dept, y_urg, pd_, pu)
            if gd != d or gu != u
        ]

    metrics = [(f"Classification (Department) - {tag}", "Accuracy", "dept_acc"),
               (f"Classification (Department) - {tag}", "Macro-F1", "dept_f1"),
               (f"Classification (Department) - {tag}", "Accuracy on civic posts only", "dept_acc_civic"),
               (f"Classification (Department) - {tag}", "Accuracy with validity gate", "dept_acc_gated"),
               (f"Classification (Urgency) - {tag}", "Accuracy", "urg_acc"),
               (f"Classification (Urgency) - {tag}", "Macro-F1", "urg_f1"),
               (f"Extraction (Location) - {tag}", "Location match", "loc_acc")]
    metrics = [m for m in metrics if any(m[2] in results.get(n, {}) for n in TRACKS)]
    for task, metric, key in metrics:
        table.append({"task": task, "metric": metric,
                      **{n: (f"{results[n][key]:.4f}" if key in results.get(n, {}) else "n/a")
                         for n in TRACKS},
                      "notes": f"{len(rows)} real Reddit posts; gold = "
                               + ("LLM labels (not human-verified)" if llm_gold else "human labels")})

    k = kappa(rows)
    if "department" in k:
        for lab in ("department", "urgency"):
            table.append({"task": f"Inter-annotator agreement - {tag}", "metric": f"Cohen kappa ({lab})",
                          "classical": f"{k[lab]:.4f}", "transformer": "",
                          "notes": f"annotator_1 vs annotator_2 on {k['n']} posts"})
    else:
        print(f"Kappa skipped: only {k['n']} rows have both annotator_1 and annotator_2 filled (need 10+).")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    write_csv_rows(EVAL_DIR / f"results_real{suffix}.csv", table,
                   ["task", "metric", "classical", "transformer", "notes"])
    write_csv_rows(EVAL_DIR / f"predictions_real{suffix}.csv", per_row, list(per_row[0].keys()))
    with open(EVAL_DIR / f"failure_examples_real{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2, ensure_ascii=False)

    print(f"\n{'Metric':<45}{'classical':>12}{'transformer':>14}")
    for r in table:
        print(f"{r['task'] + ' / ' + r['metric']:<45}{str(r['classical']):>12}{str(r['transformer']):>14}")
    print(f"\nWrote eval/results_real{suffix}.csv, predictions_real{suffix}.csv, "
          f"failure_examples_real{suffix}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(DATA_DIR / "real" / "test_real.csv"))
    main(ap.parse_args().file)
