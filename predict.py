"""Batch prediction CLI producing the submission CSV.

Format (TO CONFIRM with organisers):
    post_id,department,urgency,location,issue_type,cluster_id

Robustness guarantees (for the hidden test set):
- Text / id columns are auto-detected (case-insensitive); override with --text-col / --id-col.
- Reads UTF-8, UTF-8-with-BOM or Windows-1252 CSV/TSV.
- One bad row never crashes the run: it gets a valid fallback prediction.
- If duplicate clustering fails, every row becomes its own cluster.
- SAFETY NET (last step before writing): life-safety phrases force urgency = High.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import traceback
from pathlib import Path

from src.config import DEPARTMENTS, URGENCY_LEVELS, set_seed
from src.dedupe import TUNED_THRESHOLDS
from src.dedupe import classical as cls_dedupe
from src.dedupe import transformer as trn_dedupe
from src.io_utils import write_csv_rows
from src.pipeline import triage

LABEL_CONFIG = Path(__file__).resolve().parent / "config" / "labels.json"

SUBMISSION_COLUMNS = [
    "post_id",
    "department",
    "urgency",
    "location",
    "issue_type",
    "cluster_id",
]

TEXT_COLUMN_CANDIDATES = ["text_raw", "text", "post", "complaint", "tweet", "content", "message"]
ID_COLUMN_CANDIDATES = ["post_id", "id", "tweet_id", "complaint_id", "idx"]
MAX_CHARS = 2000

FALLBACK = {"department": "Other", "urgency": "Low", "location": "", "issue_type": "",
            "text_clean": ""}

# Hardcoded on purpose: these must always be High, whatever the model predicts.
SAFETY_KEYWORDS = ["live wire", "open manhole", "fire", "electrocution"]
# Whole words only ("fireworks" does not match); tolerates "livewire" / "live-wire".
SAFETY_RE = re.compile(
    r"\b(?:" + "|".join(r"[\s\-_]*".join(map(re.escape, k.split())) for k in SAFETY_KEYWORDS)
    + r")\b",
    re.IGNORECASE,
)


def load_label_config() -> dict:
    """Judges' label names / output format (config/labels.json). Missing or broken file -> identity."""
    import json

    try:
        return json.loads(LABEL_CONFIG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def apply_label_config(out_rows: list[dict[str, object]], cfg: dict) -> tuple[list[dict[str, object]], list[str]]:
    """Map our labels to the judges' labels, then select / rename output columns."""
    dmap, umap = cfg.get("department_map", {}), cfg.get("urgency_map", {})
    cols = cfg.get("output_columns") or SUBMISSION_COLUMNS
    renames = cfg.get("column_renames", {})
    mapped = []
    for row in out_rows:
        r = dict(row)
        r["department"] = dmap.get(str(r["department"]), r["department"])
        r["urgency"] = umap.get(str(r["urgency"]), r["urgency"])
        mapped.append({renames.get(c, c): r.get(c, "") for c in cols})
    return mapped, [renames.get(c, c) for c in cols]


def read_rows_robust(path: str | Path) -> list[dict[str, str]]:
    """Read CSV/TSV with encoding fallbacks; header names are stripped."""
    delim = "\t" if str(path).lower().endswith(".tsv") else ","
    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                reader = csv.DictReader(f, delimiter=delim)
                return [{(k or "").strip(): (v or "") for k, v in r.items()} for r in reader]
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path} as UTF-8 or cp1252")


def pick_column(columns: list[str], candidates: list[str], forced: str | None) -> str | None:
    if forced:
        if forced not in columns:
            sys.exit(f"Column '{forced}' not found. Available: {columns}")
        return forced
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def safe_triage(text: str, track: str) -> tuple[dict[str, str], bool]:
    """Run triage on one post; on any error return the fallback. Returns (result, failed)."""
    try:
        res = triage(text, track=track)
        out = {k: str(res.get(k, FALLBACK[k]) or FALLBACK[k]) for k in FALLBACK}
        out["text_clean"] = str(res.get("text_clean", ""))
        if res.get("status") == "rejected":   # gibberish: still labelled (never dropped), as Other/Low
            out["department"], out["urgency"] = "Other", "Low"
        if out["department"] not in DEPARTMENTS:
            out["department"] = FALLBACK["department"]
        if out["urgency"] not in URGENCY_LEVELS:
            out["urgency"] = FALLBACK["urgency"]
        return out, False
    except Exception:
        return dict(FALLBACK), True


def apply_safety_net(texts: list[str], out_rows: list[dict[str, object]]) -> int:
    """Force urgency=High where the raw text contains a life-safety phrase. Returns #changed."""
    changed = 0
    for text, row in zip(texts, out_rows):
        if SAFETY_RE.search(text):
            if row["urgency"] != "High":
                changed += 1
            row["urgency"] = "High"
    return changed


def predict_file(input_path: str, output_path: str, track: str = "classical",
                 text_col: str | None = None, id_col: str | None = None,
                 with_reply: bool = False) -> int:
    """Run triage + duplicate clustering on an input CSV and write predictions."""
    set_seed()
    rows = read_rows_robust(input_path)
    columns = list(rows[0].keys()) if rows else []
    tcol = pick_column(columns, TEXT_COLUMN_CANDIDATES, text_col)
    icol = pick_column(columns, ID_COLUMN_CANDIDATES, id_col)
    if rows and tcol is None:
        # last resort: the column with the longest average text
        tcol = max(columns, key=lambda c: sum(len(r.get(c, "")) for r in rows))
    print(f"Input rows: {len(rows)} | text column: {tcol!r} | id column: {icol or '(generated)'}")

    records: list[dict[str, str]] = []
    texts: list[str] = []
    failed = 0
    for idx, r in enumerate(rows, start=1):
        post_id = (r.get(icol) if icol else "") or f"ROW_{idx:04d}"
        text = str(r.get(tcol, "") or "").strip()[:MAX_CHARS]
        res, bad = safe_triage(text, track)
        failed += bad
        texts.append(text)
        records.append({"post_id": post_id, **res})

    try:
        dedupe = trn_dedupe.dedupe if track == "transformer" else cls_dedupe.dedupe
        clusters = dedupe(records, threshold=TUNED_THRESHOLDS[track]) if records else []
        if len(clusters) != len(records):
            raise ValueError("dedupe returned wrong number of clusters")
    except Exception:
        traceback.print_exc()
        print("WARNING: duplicate clustering failed - each row is its own cluster.")
        clusters = list(range(len(records)))

    out_rows = [
        {
            "post_id": rec["post_id"],
            "department": rec["department"],
            "urgency": rec["urgency"],
            "location": rec["location"],
            "issue_type": rec["issue_type"],
            "cluster_id": cid,
        }
        for rec, cid in zip(records, clusters)
    ]

    # ---- SAFETY NET: final override, right before writing ----
    overridden = apply_safety_net(texts, out_rows)
    final_rows, final_cols = apply_label_config(out_rows, load_label_config())
    if with_reply:
        from src.reply import classical as cls_reply
        from src.reply import transformer as trn_reply

        rep_mod = trn_reply if track == "transformer" else cls_reply
        for text, raw_row, out_row in zip(texts, records, final_rows):
            try:
                triage_res = triage(text, track=track, post_id=str(raw_row["post_id"]))
                triage_res["department"] = raw_row["department"]
                triage_res["urgency"] = out_row.get("urgency", raw_row["urgency"])
                out_row["reply"] = rep_mod.reply(text, triage_res, post_id=str(raw_row["post_id"]))["reply"]
            except Exception:
                out_row["reply"] = ""
        if "reply" not in final_cols:
            final_cols = [*final_cols, "reply"]
    write_csv_rows(output_path, final_rows, final_cols)

    matched = sum(bool(SAFETY_RE.search(t)) for t in texts)
    print(f"Rows that used the fallback (errors): {failed}")
    print(f"Safety net: {matched} rows matched, {overridden} upgraded to High")
    return len(out_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch civic complaint triage prediction.")
    parser.add_argument("--input", required=True, help="Input CSV/TSV path")
    parser.add_argument("--output", required=True, help="Output predictions CSV path")
    parser.add_argument("--track", choices=["classical", "transformer"], default="classical")
    parser.add_argument("--text-col", help="Name of the text column (auto-detected if omitted)")
    parser.add_argument("--id-col", help="Name of the id column (auto-detected if omitted)")
    parser.add_argument("--with-reply", action="store_true", help="Append a drafted citizen reply column")
    args = parser.parse_args()

    n = predict_file(args.input, args.output, track=args.track,
                     text_col=args.text_col, id_col=args.id_col, with_reply=args.with_reply)
    print(f"Wrote {n} predictions ({args.track} track) to {args.output}")


if __name__ == "__main__":
    main()
