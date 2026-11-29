"""Evaluate and tune the input validity gate (src/validity.py).

    python -m src.eval_validity

Sets
- NONSENSE: hand-written non-complaints (gibberish, chit-chat, spam, off-topic) - should be flagged.
- SHORT_GENUINE: hand-written short but real complaints - should pass.
- Held-out genuine: val.csv + test.csv (300 posts) - should pass.
- Real genuine: data/real/test_real.csv if present - should pass.

Threshold rule: maximise (non-complaints caught - false flags), subject to false flags <= 5% on held-out
posts and <= 10% on short genuine complaints; ties go to the lower threshold. Writes eval/validity_results.csv. Copy the chosen threshold into
src/validity.py:CONFIDENCE_THRESHOLD.
"""

from __future__ import annotations

import csv

from src import validity
from src.classify import classical as cls_clf
from src.config import DATA_DIR, EVAL_DIR, SPLITS_DIR
from src.io_utils import read_csv_rows, write_csv_rows

NONSENSE = [
    "jj", "asdf", "qwerty", "hello", "hi there", "test", "lol ok", "ok", "hmm", "aaaaaa",
    "????", "123456", "🙏🙏🙏", "...", "xyz abc", "bla bla bla", "sdfgh jkl", "random text here",
    "good morning everyone", "what is the time now", "nice weather today", "i love biryani",
    "who won the match yesterday", "subscribe to my channel", "happy birthday bro",
    "my name is ravi", "how are you doing", "the movie was great", "cricket score please",
    "buy cheap phones now", "good night all", "see you tomorrow", "lets go for coffee",
    "this song is amazing", "exam results came out", "my cat is sleeping",
    "maga hegidiya", "oota aayta", "yen samachara", "chennagide",
]
SHORT_GENUINE = [
    "no water", "current illa", "kasa", "pothole here", "streetlight off", "manhole open",
    "signal not working", "neeru illa 3 dina", "road full gundi", "garbage not collected",
    "power cut again", "drain block aagide", "tree fell on road", "live wire hanging",
    "stray dogs menace",
]
MAX_FALSE_FLAG = 0.05        # on held-out val+test posts
MAX_SHORT_FALSE_FLAG = 0.10  # on short genuine complaints
GRID = [round(0.05 * k, 2) for k in range(1, 15)]  # 0.05 .. 0.70


def _flagged(text: str, threshold: float) -> bool:
    old = validity.CONFIDENCE_THRESHOLD
    validity.CONFIDENCE_THRESHOLD = threshold
    try:
        return validity.check_validity(text)["status"] != "ok"
    finally:
        validity.CONFIDENCE_THRESHOLD = old


def _rate(texts: list[str], threshold: float) -> float:
    return sum(_flagged(t, threshold) for t in texts) / len(texts) if texts else float("nan")


def main() -> None:
    held = [r["text_raw"] for r in read_csv_rows(SPLITS_DIR / "val.csv") + read_csv_rows(SPLITS_DIR / "test.csv")]
    real_path = DATA_DIR / "real" / "test_real.csv"
    real: list[str] = []
    if real_path.exists():
        with open(real_path, encoding="utf-8-sig", newline="") as f:
            real = [r["text_raw"] for r in csv.DictReader(f) if r.get("text_raw", "").strip()
                    and r.get("department") != "Other"]

    print(f"{'threshold':>9} {'nonsense caught':>16} {'short genuine flagged':>22} "
          f"{'held-out flagged':>17} {'real flagged':>13}")
    best, best_score = GRID[0], -1.0
    rows = []
    for th in GRID:
        caught, short_ff, held_ff = _rate(NONSENSE, th), _rate(SHORT_GENUINE, th), _rate(held, th)
        real_ff = _rate(real, th) if real else float("nan")
        rows.append((th, caught, short_ff, held_ff, real_ff))
        # pick the threshold with the best (caught - false flags); ties -> the lower threshold
        score = caught - short_ff - held_ff
        if held_ff <= MAX_FALSE_FLAG and short_ff <= MAX_SHORT_FALSE_FLAG and score > best_score:
            best, best_score = th, score
        print(f"{th:>9.2f} {caught:>16.1%} {short_ff:>22.1%} {held_ff:>17.1%} {real_ff:>13.1%}")

    sel = next(r for r in rows if r[0] == best)
    layer12 = sum(validity.check_validity(t)["status_reason"] != validity.REASONS["low_confidence"]
                  and validity.check_validity(t)["status"] != "ok" for t in NONSENSE) / len(NONSENSE)
    print(f"\nChosen threshold: {best}  (best caught-minus-false-flags with held-out <= {MAX_FALSE_FLAG:.0%}, short complaints <= {MAX_SHORT_FALSE_FLAG:.0%}; ties -> lower)")
    print(f"Nonsense caught by layers 1-2 alone (no model): {layer12:.1%}")
    print("Department-confidence examples:",
          {t: round(cls_clf.department_confidence(t), 3) for t in ["jj", "hello", "no water", "Silk Board hatra pothole"]})

    out = [
        {"task": "Validity gate", "metric": "Non-complaints flagged", "value": f"{sel[1]:.4f}",
         "notes": f"{len(NONSENSE)} hand-written non-complaints; threshold={best}"},
        {"task": "Validity gate", "metric": "Short genuine complaints flagged (false flags)",
         "value": f"{sel[2]:.4f}", "notes": f"{len(SHORT_GENUINE)} hand-written short complaints"},
        {"task": "Validity gate", "metric": "Held-out complaints flagged (false flags)",
         "value": f"{sel[3]:.4f}", "notes": f"{len(held)} val+test posts"},
    ]
    if real:
        out.append({"task": "Validity gate", "metric": "Real complaints flagged (false flags)",
                    "value": f"{sel[4]:.4f}", "notes": f"{len(real)} real non-Other posts"})
    write_csv_rows(EVAL_DIR / "validity_results.csv", out, ["task", "metric", "value", "notes"])
    print("Wrote eval/validity_results.csv")


if __name__ == "__main__":
    main()
