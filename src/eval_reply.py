"""Evaluate citizen reply drafting (classical vs transformer) on val.csv and 300 real posts."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from src.config import DATA_DIR, EVAL_DIR, SPLITS_DIR, set_seed
from src.io_utils import read_csv_rows, write_csv_rows
from src.pipeline import triage
from src.reply import classical as cls_reply
from src.reply import transformer as trn_reply
from src.reply.style import compute_style, detect_script


def _load_gazetteer_places() -> list[str]:
    return [r["locality"].strip() for r in read_csv_rows(DATA_DIR / "gazetteer.csv") if r.get("locality")]


def _evaluate_split(
    name: str,
    rows: list[dict[str, str]],
    track: str,
    gazetteer_places: list[str],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    rep_mod = trn_reply if track == "transformer" else cls_reply

    kn_gaps: list[float] = []
    cmi_gaps: list[float] = []
    style_matches = 0

    fact_total = 0
    fact_exact = 0
    hallucinated_place = 0

    kn_script_total = 0
    kn_script_match = 0

    samples: list[dict[str, str]] = []

    for i, r in enumerate(rows):
        text = r.get("text_raw", "")
        post_id = r.get("post_id", f"ROW_{i+1}")
        tri = triage(text, track=track, post_id=post_id)
        out = rep_mod.reply(text, tri, post_id=post_id)
        reply_text = out["reply"]
        post_style = out["reply_style"]
        reply_style = compute_style(reply_text)

        kn_gaps.append(abs(post_style["kannada_share"] - reply_style["kannada_share"]))
        cmi_gaps.append(abs(post_style["cmi"] - reply_style["cmi"]))
        if post_style["style"] == reply_style["style"]:
            style_matches += 1

        if post_style["script"] == "Kannada":
            kn_script_total += 1
            if detect_script(reply_text) == "Kannada":
                kn_script_match += 1

        is_complaint = (
            tri.get("status") != "rejected"
            and tri.get("civic_relevant", True)
            and not tri.get("civic_discussion", False)
        )
        if is_complaint:
            loc = (tri.get("location") or "").strip()
            issue = (tri.get("issue_type") or "").strip()
            if loc or issue:
                fact_total += 1
                loc_ok = (not loc) or (loc.lower() in reply_text.lower())
                issue_ok = (not issue) or (issue.lower() in reply_text.lower())
                if loc_ok and issue_ok:
                    fact_exact += 1

            # Check for any other gazetteer place name not in the predicted location or input text
            other_hit = False
            for place in gazetteer_places:
                if place.lower() == loc.lower():
                    continue
                if re.search(rf"\b{re.escape(place)}\b", reply_text, re.IGNORECASE) and not re.search(
                    rf"\b{re.escape(place)}\b", text, re.IGNORECASE
                ):
                    other_hit = True
                    break
            if other_hit:
                hallucinated_place += 1

        samples.append({
            "post_id": post_id,
            "style": post_style["style"],
            "post": text,
            "reply": reply_text,
        })

    n = max(1, len(rows))
    metrics = {
        "split": name,
        "track": track,
        "n_posts": len(rows),
        "kn_share_gap": round(sum(kn_gaps) / n, 4),
        "cmi_gap": round(sum(cmi_gaps) / n, 2),
        "style_match_rate": round(style_matches / n, 4),
        "fact_exact_rate": round(fact_exact / max(1, fact_total), 4),
        "other_place_rate": round(hallucinated_place / max(1, fact_total), 4),
        "kannada_script_match_rate": round(kn_script_match / max(1, kn_script_total), 4) if kn_script_total else "N/A",
    }
    return metrics, samples


def write_review_sheet(samples: list[dict[str, str]], out_path: Path) -> None:
    """Write a 30-post blank human-rating Excel sheet (eval/reply_review.xlsx)."""
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Reply Review"
    ws.append(["post", "reply", "natural 1-5", "same mix yes/no", "correct facts yes/no"])

    # Pick up to 30 diverse posts across styles
    by_style: dict[str, list[dict[str, str]]] = {}
    for s in samples:
        by_style.setdefault(s["style"], []).append(s)

    picked: list[dict[str, str]] = []
    while len(picked) < 30 and any(by_style.values()):
        for st in list(by_style.keys()):
            if by_style[st] and len(picked) < 30:
                picked.append(by_style[st].pop(0))

    for row in picked[:30]:
        ws.append([row["post"], row["reply"], "", "", ""])

    wb.save(out_path)


def main() -> None:
    set_seed(42)
    os.environ["REPLY"] = "0"  # eval calls reply modules directly after triage()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    gazetteer_places = _load_gazetteer_places()

    val_rows = read_csv_rows(SPLITS_DIR / "val.csv")
    real_path = DATA_DIR / "real" / "test_real_llm.csv"
    real_rows = read_csv_rows(real_path) if real_path.exists() else []

    results: list[dict[str, Any]] = []
    review_pool: list[dict[str, str]] = []

    for split_name, rows in [("val", val_rows), ("real_300", real_rows)]:
        if not rows:
            continue
        for track in ("classical", "transformer"):
            m, samples = _evaluate_split(split_name, rows, track, gazetteer_places)
            results.append(m)
            if track == "classical":
                review_pool.extend(samples[:20])

    cols = [
        "split", "track", "n_posts", "kn_share_gap", "cmi_gap",
        "style_match_rate", "fact_exact_rate", "other_place_rate", "kannada_script_match_rate",
    ]
    write_csv_rows(EVAL_DIR / "reply_results.csv", results, cols)
    write_review_sheet(review_pool, EVAL_DIR / "reply_review.xlsx")
    print(f"Wrote {EVAL_DIR / 'reply_results.csv'} and {EVAL_DIR / 'reply_review.xlsx'}")


if __name__ == "__main__":
    main()
