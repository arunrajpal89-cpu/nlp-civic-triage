"""Train both classification tracks on synthetic + real 'silver' posts, choosing the real-data weight on a
held-out slice of the silver data (never on the test set).

    python -m src.train_real

Inputs (data/real/, git-ignored): silver_sheet.csv + silver_labels_part*.csv (300 real posts, LLM-labelled),
label_sheet.csv + llm_labels.csv, test_extra_sheet.csv + llm_labels_extra.csv (300-post real test set).
Steps
  1. Write data/real/test_real_llm.csv - the enlarged 300-post real test set (gold = LLM labels).
  2. Hold out 60 silver posts as a dev set; for each weight w in {1, 2, 4} (real posts repeated w times),
     train on train_aug + 240 silver x w and score dev department + urgency accuracy.
  3. Retrain on train_aug + all 300 silver x best w -> data/real/train_real.csv and the shipped models.
"""

from __future__ import annotations

import csv
import random

from sklearn.metrics import accuracy_score

from src.classify import classical, transformer
from src.config import DATA_DIR, SPLITS_DIR, set_seed
from src.io_utils import read_csv_rows, write_csv_rows

REAL = DATA_DIR / "real"
COLS = ["post_id", "text_raw", "location", "landmark", "issue_type", "department", "urgency",
        "source", "annotator_1", "annotator_2", "source_url"]
WEIGHTS = (1, 2, 4)


def _csv(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _labelled(sheet: list[dict[str, str]], labels: dict[str, str], source: str) -> list[dict[str, str]]:
    out = []
    for r in sheet:
        lab = labels.get(r["post_id"], "")
        if "|" in lab:
            dep, urg = lab.split("|", 1)
            out.append({**{c: r.get(c, "") for c in COLS}, "department": dep, "urgency": urg,
                        "source": r.get("source") or source, "annotator_2": lab})
    return out


def build_test() -> list[dict[str, str]]:
    old = _labelled(_csv(REAL / "label_sheet.csv"),
                    {r["post_id"]: r["annotator_2"] for r in _csv(REAL / "llm_labels.csv")}, "real_reddit")
    extra = _labelled(_csv(REAL / "test_extra_sheet.csv"),
                      {r["post_id"]: r["annotator_2"] for r in _csv(REAL / "llm_labels_extra.csv")}, "real_reddit")
    test = old + extra
    write_csv_rows(REAL / "test_real_llm.csv", test, COLS)
    print(f"Real test set: {len(test)} posts ({len(old)} original + {len(extra)} new) -> data/real/test_real_llm.csv")
    return test


def silver() -> list[dict[str, str]]:
    labels = {}
    for part in sorted(REAL.glob("silver_labels_part*.csv")):
        labels.update({r["post_id"]: r["label"] for r in _csv(part)})
    rows = _labelled(_csv(REAL / "silver_sheet.csv"), labels, "silver_llm")
    for r in rows:
        r["source"] = "silver_llm_" + r["source"]
    return rows


def _train_and_score(train_rows, val_rows, dev_rows) -> float:
    classical.train_classical_classifiers(train_rows, val_rows)
    transformer.train_transformer_classifiers(train_rows, val_rows)
    classical._CLF_CACHE, transformer._TRANS_CACHE = None, None
    scores = []
    for mod in (classical, transformer):
        preds = [mod.classify(r["text_raw"]) for r in dev_rows]
        scores.append(accuracy_score([r["department"] for r in dev_rows], [p["department"] for p in preds]))
        scores.append(accuracy_score([r["urgency"] for r in dev_rows], [p["urgency"] for p in preds]))
    return sum(scores) / len(scores)


def main() -> None:
    set_seed()
    build_test()
    base = read_csv_rows(SPLITS_DIR / "train_aug.csv")
    val = read_csv_rows(SPLITS_DIR / "val.csv")
    sil = silver()
    random.seed(42)
    random.shuffle(sil)
    dev, sil_train = sil[:60], sil[60:]
    print(f"Silver: {len(sil)} real posts -> {len(sil_train)} train / {len(dev)} dev (weight selection only)")

    results = {}
    for w in WEIGHTS:
        results[w] = _train_and_score(base + sil_train * w, val, dev)
        print(f"  weight x{w}: mean dev accuracy (dept+urgency, both tracks) = {results[w]:.4f}")
    best = max(results, key=lambda w: (round(results[w], 4), -w))
    print(f"Chosen real-data weight: x{best}")

    final = base + sil * best
    write_csv_rows(REAL / "train_real.csv", final, COLS)
    classical.train_classical_classifiers(final, val)
    transformer.train_transformer_classifiers(final, val)
    print(f"Shipped models retrained on data/real/train_real.csv: {len(base)} synthetic + {len(sil)} real x{best}")


if __name__ == "__main__":
    main()
