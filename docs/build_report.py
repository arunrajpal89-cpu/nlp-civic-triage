"""Convert docs/REPORT.md into docs/REPORT.docx (A4, compact, for the two-page submission).

    python docs/build_report.py

Handles the subset of Markdown used in REPORT.md: #/## headings, paragraphs, numbered lists,
pipe tables, **bold** and *italic*.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
NAVY = RGBColor(0x0B, 0x3D, 0x6B)


def add_runs(par, text: str, size: float) -> None:
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part:
            continue
        bold, italic = part.startswith("**"), part.startswith("*") and not part.startswith("**")
        code = part.startswith("`")
        run = par.add_run(part.strip("*`") if (bold or italic or code) else part)
        run.bold, run.italic = bold, italic
        run.font.size = Pt(size)
        if code:
            run.font.name = "Consolas"


def main() -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(1.6))
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(9.5)

    lines = (ROOT / "REPORT.md").read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i]); i += 1
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in block
                     if not re.fullmatch(r"\|[\s:|-]+\|", r.strip())]
            t = doc.add_table(rows=len(cells), cols=len(cells[0]))
            t.style, t.alignment = "Light Grid Accent 1", WD_TABLE_ALIGNMENT.CENTER
            for r, row in enumerate(cells):
                for c, val in enumerate(row):
                    p = t.cell(r, c).paragraphs[0]
                    add_runs(p, val, 8.5)
                    if r == 0:
                        for run in p.runs:
                            run.bold = True
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
            continue
        if line.startswith("# "):
            h = doc.add_heading(line[2:], level=0)
            h.runs[0].font.size, h.runs[0].font.color.rgb = Pt(16), NAVY
        elif line.startswith("## "):
            h = doc.add_heading(line[3:], level=1)
            h.runs[0].font.size, h.runs[0].font.color.rgb = Pt(12), NAVY
        elif re.match(r"\d+\. ", line):
            add_runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+\. ", "", line), 9.5)
        else:
            p = doc.add_paragraph()
            add_runs(p, line, 9.5)
            p.paragraph_format.space_after = Pt(3)
        i += 1

    out = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "REPORT.docx")
    doc.save(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
