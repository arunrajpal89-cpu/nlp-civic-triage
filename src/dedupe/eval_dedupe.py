"""Evaluate classical vs transformer duplicate grouping (pairwise P, R, F1).

Protocol
- Gold duplicates: two posts with the same (location, department, issue_type), location non-empty.
- Metadata used for grouping is PREDICTED by the classical pipeline (department via classify,
  location/issue via extract) - never the gold columns - so the score reflects the real system.
  Both tracks get the same predicted metadata; only the text-similarity method differs.
- Threshold tuned on train.csv (dedupe has no trained weights, so train is a fair tuning set),
  then evaluated once on the held-out val+test posts (300 posts; test alone has only 7 gold pairs).
"""

from __future__ import annotations

import argparse
import itertools

from src.classify import classical as cls_clf
from src.config import SPLITS_DIR, set_seed
from src.dedupe import classical, transformer
from src.extract import classical as cls_ext
from src.io_utils import read_csv_rows
from src.privacy import scrub_pii

THRESHOLDS = [round(0.10 + 0.05 * k, 2) for k in range(18)]  # 0.10 .. 0.95


def _gold(rows: list[dict[str, str]]) -> list[tuple[str, str, str]]:
    return [(r["location"].strip().lower(), r["department"], r["issue_type"].strip().lower())
            for r in rows]


def _with_predicted_meta(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for r in rows:
        text = scrub_pii(r["text_raw"])
        ext = cls_ext.extract(text)
        out.append({
            "text_raw": text,
            "department": cls_clf.classify(text)["department"],
            "location": ext.get("location", ""),
            "issue_type": ext.get("issue_type", ""),
        })
    return out


def _pairwise_prf(pred: list[int], gold: list[tuple[str, str, str]]) -> tuple[float, float, float]:
    tp = fp = fn = 0
    for i, j in itertools.combinations(range(len(pred)), 2):
        same_pred = pred[i] == pred[j]
        same_gold = bool(gold[i][0]) and gold[i] == gold[j]
        tp += same_pred and same_gold
        fp += same_pred and not same_gold
        fn += (not same_pred) and same_gold
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def run_eval(small: bool = False) -> dict[str, dict[str, float]]:
    set_seed()
    tune_rows = read_csv_rows(SPLITS_DIR / "train.csv")
    eval_rows = read_csv_rows(SPLITS_DIR / "val.csv") + read_csv_rows(SPLITS_DIR / "test.csv")
    if small:
        tune_rows, eval_rows = tune_rows[:150], eval_rows[:100]

    tune_rec, eval_rec = _with_predicted_meta(tune_rows), _with_predicted_meta(eval_rows)
    tune_gold, eval_gold = _gold(tune_rows), _gold(eval_rows)
    n_pairs = sum(1 for i, j in itertools.combinations(range(len(eval_gold)), 2)
                  if eval_gold[i][0] and eval_gold[i] == eval_gold[j])

    results: dict[str, dict[str, float]] = {}
    for track_name, mod in [("classical", classical), ("transformer", transformer)]:
        tune_sim = mod.compute_similarity_matrix(tune_rec)
        best_th, best_f1 = THRESHOLDS[0], -1.0
        for th in THRESHOLDS:
            f1 = _pairwise_prf(classical._connected_components(len(tune_rec), tune_sim, th),
                               tune_gold)[2]
            if f1 > best_f1:
                best_th, best_f1 = th, f1

        clusters = mod.dedupe(eval_rec, threshold=best_th)
        p, r, f1 = _pairwise_prf(clusters, eval_gold)
        results[track_name] = {"threshold": best_th, "precision": p, "recall": r, "f1": f1,
                               "n_clusters": len(set(clusters)), "gold_pairs": n_pairs,
                               "n_posts": len(eval_rec)}
        print(f"Dedupe [{track_name}] (th={best_th}, tuned on train F1={best_f1:.4f}): "
              f"P={p:.4f} R={r:.4f} F1={f1:.4f} clusters={len(set(clusters))} "
              f"| held-out posts={len(eval_rec)}, gold pairs={n_pairs}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    run_eval(small=args.small)
