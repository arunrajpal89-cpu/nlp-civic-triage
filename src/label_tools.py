"""Human-labelling helpers for the real test set.

    python -m src.label_tools make-xlsx   # data/real/label_sheet.csv -> data/real/label_sheet.xlsx
    python -m src.label_tools finalize    # labelled xlsx + llm_labels.csv -> data/real/test_real.csv

make-xlsx: one row per post, wrapped text, dropdowns for department/urgency, frozen header.
           The LLM's labels are NOT included, so the human labels blind.
finalize : keeps rows where department AND urgency are filled, sets annotator_1 =
           "Department|Urgency" automatically, merges annotator_2 from llm_labels.csv by post_id,
           and writes test_real.csv in the full 11-column schema used by check_real / eval_real.
"""

from __future__ import annotations

import csv
import sys

from src.config import DATA_DIR, DEPARTMENTS, URGENCY_LEVELS
from src.io_utils import write_csv_rows

REAL = DATA_DIR / "real"
SHEET_CSV, SHEET_XLSX = REAL / "label_sheet.csv", REAL / "label_sheet.xlsx"
LLM_CSV, OUT_CSV = REAL / "llm_labels.csv", REAL / "test_real.csv"
COLUMNS = ["post_id", "text_raw", "location", "landmark", "issue_type", "department",
           "urgency", "source", "annotator_1", "annotator_2", "source_url"]
XLSX_COLS = ["post_id", "text_raw", "department", "urgency", "location"]


def _read_csv(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def make_xlsx() -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    rows = _read_csv(SHEET_CSV)
    wb = Workbook()
    ws = wb.active
    ws.title = "label"
    ws.append(XLSX_COLS)
    for r in rows:
        ws.append([r["post_id"], r["text_raw"], "", "", ""])

    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="0B3D6B")
    for col, width in zip("ABCDE", (9, 90, 30, 12, 22)):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"

    lists = wb.create_sheet("lists")
    for i, d in enumerate(DEPARTMENTS, start=1):
        lists.cell(row=i, column=1, value=d)
    for i, u in enumerate(URGENCY_LEVELS, start=1):
        lists.cell(row=i, column=2, value=u)
    lists.sheet_state = "hidden"
    n = len(rows) + 1
    dv_d = DataValidation(type="list", formula1=f"=lists!$A$1:$A${len(DEPARTMENTS)}", allow_blank=True)
    dv_u = DataValidation(type="list", formula1=f"=lists!$B$1:$B${len(URGENCY_LEVELS)}", allow_blank=True)
    ws.add_data_validation(dv_d)
    ws.add_data_validation(dv_u)
    dv_d.add(f"C2:C{n}")
    dv_u.add(f"D2:D{n}")
    wb.save(SHEET_XLSX)
    print(f"Wrote {SHEET_XLSX} ({len(rows)} posts). Fill department, urgency, location; save; then run finalize.")


def finalize() -> None:
    from openpyxl import load_workbook

    base = {r["post_id"]: r for r in _read_csv(SHEET_CSV)}
    llm = {r["post_id"]: r["annotator_2"] for r in _read_csv(LLM_CSV)} if LLM_CSV.exists() else {}
    ws = load_workbook(SHEET_XLSX, read_only=True)["label"]
    it = ws.iter_rows(values_only=True)
    header = [str(h).strip() for h in next(it)]
    out, skipped, bad = [], 0, []
    for vals in it:
        r = {h: ("" if v is None else str(v).strip()) for h, v in zip(header, vals)}
        if not r.get("post_id"):
            continue
        dep, urg = r.get("department", ""), r.get("urgency", "")
        if not dep or not urg:
            skipped += 1
            continue
        if dep not in DEPARTMENTS or urg not in URGENCY_LEVELS:
            bad.append(f"{r['post_id']}: '{dep}' / '{urg}'")
            continue
        src = base[r["post_id"]]
        out.append({**{c: src.get(c, "") for c in COLUMNS},
                    "department": dep, "urgency": urg, "location": r.get("location", ""),
                    "annotator_1": f"{dep}|{urg}", "annotator_2": llm.get(r["post_id"], "")})
    if bad:
        print("Fix these invalid labels first:\n  " + "\n  ".join(bad))
        sys.exit(1)
    write_csv_rows(OUT_CSV, out, COLUMNS)
    print(f"Wrote {OUT_CSV}: {len(out)} labelled rows ({skipped} unlabelled skipped); "
          f"annotator_2 filled for {sum(bool(r['annotator_2']) for r in out)}")


def llm_gold() -> None:
    """Interim test file whose gold labels are the LLM's (annotator_2), clearly separate from
    the human file. Written to data/real/test_real_llm.csv; location left blank (not annotated)."""
    base = _read_csv(SHEET_CSV)
    llm = {r["post_id"]: r["annotator_2"] for r in _read_csv(LLM_CSV)}
    out = []
    for r in base:
        lab = llm.get(r["post_id"], "")
        if "|" not in lab:
            continue
        dep, urg = lab.split("|", 1)
        out.append({**{c: r.get(c, "") for c in COLUMNS}, "department": dep, "urgency": urg,
                    "annotator_1": "", "annotator_2": lab, "location": ""})
    dest = REAL / "test_real_llm.csv"
    write_csv_rows(dest, out, COLUMNS)
    print(f"Wrote {dest}: {len(out)} rows with LLM labels as gold (NOT human-verified)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"make-xlsx": make_xlsx, "finalize": finalize, "llm-gold": llm_gold}.get(
        cmd, lambda: sys.exit(__doc__))()
