"""Word-level LID on the human-labelled CoLI-Kanglish benchmark (ICON 2022, Roman-script Kannada-English).

    python -m src.eval_coli "<dir with Train_Kanglish.csv and Test_withLabels_Kanglish.csv>"

Scores, on test words tagged `en` or `kn` (names / locations / mixed / other excluded - our tag set is en/kn/other):
  1. classical heuristic - lexicon + char-trigram LID (the original method)
  2. transformer - our MiniLM token-embedding LID head (src/normalise/transformer.py)
  3. shipped    - char (1-5)-gram TF-IDF + Logistic Regression trained on CoLI train (en/kn words);
                  src/normalise/classical.py uses it after the Kannada-slang lexicon
Writes eval/coli_results.csv and, for (3), models/lid_coli.pkl.
Data source: github.com/pritamdeka/CoLI-Kanglish (MIT), mirror of the ICON 2022 shared-task data.
"""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from src.config import EVAL_DIR, MODELS_DIR, SEED
from src.io_utils import write_csv_rows
from src.normalise import classical, transformer

LID_COLI_PATH = MODELS_DIR / "lid_coli.pkl"


def _load(path: Path) -> list[tuple[str, str]]:
    with open(path, encoding="utf-8", errors="replace") as f:
        return [(r["word"].strip(), r["tag"].strip()) for r in csv.DictReader(f)
                if r.get("tag", "").strip() in ("en", "kn") and r.get("word", "").strip()]


def _tag(mod, word: str) -> str:
    tags = mod.normalise(word)["lang_tags"]
    return tags[0][1] if tags else "other"


def main(data_dir: str) -> None:
    d = Path(data_dir)
    train, test = _load(d / "Train_Kanglish.csv"), _load(d / "Test_withLabels_Kanglish.csv")
    words, gold = [w for w, _ in test], [t for _, t in test]
    print(f"CoLI-Kanglish: train {len(train)} en/kn words, test {len(test)} en/kn words (human-labelled)")

    def heuristic(w: str) -> str:   # classical LID with the trained model switched off (original method)
        saved, saved_tried = classical._LID_MODEL, classical._LID_TRIED
        classical._LID_MODEL, classical._LID_TRIED = None, True
        try:
            return _tag(classical, w)
        finally:
            classical._LID_MODEL, classical._LID_TRIED = saved, saved_tried

    rows = []
    for name, predict in [("classical heuristic (lexicon + char-trigram)", heuristic),
                          ("transformer (MiniLM head)", lambda w: _tag(transformer, w))]:
        pred = [predict(w) for w in words]
        acc = accuracy_score(gold, pred)
        f1 = f1_score(gold, pred, average="macro", labels=["en", "kn"], zero_division=0)
        rows.append({"method": name, "accuracy": f"{acc:.4f}", "macro_f1": f"{f1:.4f}", "n": len(test)})
        print(f"{name:<40} acc={acc:.4f} macro_f1={f1:.4f}")

    pipe = Pipeline([("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), lowercase=True, sublinear_tf=True)),
                     ("clf", LogisticRegression(C=4.0, max_iter=2000, random_state=SEED))])
    pipe.fit([w for w, _ in train], [t for _, t in train])
    pred = list(pipe.predict(words))
    acc = accuracy_score(gold, pred)
    f1 = f1_score(gold, pred, average="macro", labels=["en", "kn"], zero_division=0)
    rows.append({"method": "classical shipped: lexicon + char n-gram LR (CoLI train)", "accuracy": f"{acc:.4f}", "macro_f1": f"{f1:.4f}",
                 "n": len(test)})
    print(f"{'classical shipped: lexicon + char n-gram LR':<40} acc={acc:.4f} macro_f1={f1:.4f}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LID_COLI_PATH, "wb") as f:
        pickle.dump(pipe, f)
    write_csv_rows(EVAL_DIR / "coli_results.csv", rows, ["method", "accuracy", "macro_f1", "n"])
    print("Wrote eval/coli_results.csv and models/lid_coli.pkl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    main(ap.parse_args().data_dir)
