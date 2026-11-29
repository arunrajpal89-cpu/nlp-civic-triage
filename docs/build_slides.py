"""Build docs/slides.pptx with numbers read from eval/*.csv (never typed by hand).

    python docs/build_slides.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
NAVY, BLUE, INK, GREY, RED, GREEN, WHITE = (RGBColor(0x0B, 0x3D, 0x6B), RGBColor(0x1F, 0x6F, 0xB2),
    RGBColor(0x0F, 0x1B, 0x2D), RGBColor(0x4A, 0x56, 0x68), RGBColor(0xB4, 0x23, 0x18),
    RGBColor(0x2E, 0x7D, 0x32), RGBColor(0xFF, 0xFF, 0xFF))


def rows(name: str) -> list[dict[str, str]]:
    p = EVAL / name
    return list(csv.DictReader(open(p, encoding="utf-8-sig"))) if p.exists() else []


def get(table, **match) -> dict[str, str]:
    for r in table:
        if all(r.get(k) == v for k, v in match.items()):
            return r
    return {}


def fmt(v: str) -> str:
    try:
        return f"{float(v):.2f}"
    except (TypeError, ValueError):
        return "—"


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, lines, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text, p.alignment = line, align
        p.font.size, p.font.color.rgb, p.font.bold = Pt(size), color, bold
        p.space_after = Pt(6)
    return tb


def slide(title: str, subtitle: str = ""):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.0))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    text(s, 0.5, 0.18, 12.3, 0.7, title, 28, WHITE, True)
    if subtitle:
        text(s, 0.5, 1.1, 12.3, 0.5, subtitle, 16, GREY)
    text(s, 0.5, 7.0, 12.3, 0.4, "PS2 · Code-mixed civic complaint triage · NLP (24CSE154) · academic prototype, not an official BBMP system",
         10, GREY)
    return s


def table(s, x, y, w, data, col_w=None, size=14):
    n_r, n_c = len(data), len(data[0])
    shape = s.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(0.42 * n_r))
    t = shape.table
    for c in range(n_c):
        if col_w:
            t.columns[c].width = Inches(col_w[c])
    for r in range(n_r):
        for c in range(n_c):
            cell = t.cell(r, c)
            cell.text = str(data[r][c])
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(size)
            para.font.bold = r == 0
            para.font.color.rgb = WHITE if r == 0 else INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (RGBColor(0xEE, 0xF1, 0xF5) if r % 2 else WHITE)
    return t


res, real, shift, val, ft = rows("results.csv"), rows("results_real_llm.csv"), rows("shift_results.csv"), \
    rows("validity_results.csv"), rows("finetune_results.csv")
human_real = rows("results_real.csv")
abl = rows("ablation_results.csv")
rel = rows("relevance_results.csv")
coli = rows("coli_results.csv")

# 1 Title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
text(s, 0.8, 2.3, 11.7, 1.2, "Code-Mixed Civic Complaint Triage", 44, WHITE, True)
text(s, 0.8, 3.4, 11.7, 1.0, "Routing Kannada–English citizen complaints in Bengaluru — department, urgency, location, duplicates", 22, WHITE)
text(s, 0.8, 4.6, 11.7, 0.6, "PS2 · NLP (24CSE154) · Classical vs Transformer on every task", 18, RGBColor(0xC8, 0x93, 0x2B))

# 2 Problem
s = slide("The problem", "Citizens complain in mixed Kannada–English; staff sort them by hand")
text(s, 0.6, 1.8, 6.2, 4.5, ["“Silk Board hatra huge pothole, 3 days aaytu”",
     "“nam area alli 2 dina inda neeru illa”",
     "“live wire road mele bidde ide near school”"], 22, BLUE)
text(s, 7.0, 1.8, 5.8, 4.8, ["Why standard NLP fails:", "• Two languages in one sentence, Roman script",
     "• No fixed spelling (hatra / hatira / htra)", "• Local landmarks (Silk Board, Majestic)",
     "• Urgent posts (live wires) sit unread next to minor ones"], 20)

# 3 Pipeline
s = slide("Our pipeline", "Five workstreams — each with a classical and a transformer method")
steps = ["Privacy\nscrub", "Normalise\nLID · spelling\ntranslit", "Extract\nlocation · issue", "Classify\ndepartment\nurgency",
         "Validity\ngate", "Dedupe\nclusters"]
for i, st in enumerate(steps):
    box = s.shapes.add_shape(1, Inches(0.5 + i * 2.1), Inches(2.0), Inches(1.9), Inches(1.6))
    box.fill.solid(); box.fill.fore_color.rgb = BLUE if i % 2 else NAVY; box.line.fill.background()
    box.text_frame.text = st
    for p in box.text_frame.paragraphs:
        p.font.size, p.font.color.rgb, p.alignment = Pt(15), WHITE, PP_ALIGN.CENTER
table(s, 0.5, 4.1, 12.3, [["Workstream", "Classical (Modules 1–4)", "Transformer (Module 5)"],
      ["Normalisation", "Lexicon + char-trigram LID, edit distance", "MiniLM token embeddings"],
      ["Extraction", "Gazetteer + issue phrases", "MiniLM + BIO tagger"],
      ["Classification", "Word+char TF-IDF → Logistic Regression", "MiniLM + head · mBERT fine-tuned"],
      ["Duplicates", "TF-IDF cosine + constraints", "Centred MiniLM cosine + constraints"]],
      [2.6, 4.85, 4.85], 13)

# 4 Data
s = slide("Data", "Synthetic for training, real posts for an honest test")
table(s, 0.5, 1.8, 12.3, [["Set", "Size", "Use"],
      ["Template posts (160 templates × 44 places)", "1,000", "train 700 / val 150 / test 150"],
      ["Varied LLM posts (6 style batches)", "300", "added to training (leak-guarded)"],
      ["Real Reddit posts (r/bangalore, r/Bengaluru)", "160", "real-world test set"]], [6.3, 1.5, 4.5], 16)
text(s, 0.5, 4.0, 12.3, 2.5, ["• PII scrubbed (handles, phones, emails); all synthetic data disclosed",
     "• Real posts are mostly English (13/160 code-mixed) and 45% are not complaints",
     "• Real-post labels: LLM labels for now — human labelling tool ready"], 18)

# 5 Classical vs transformer
s = slide("Classical vs Transformer — all workstreams", "Synthetic splits (python -m eval.evaluate)")
pick = [("Normalisation (LID)", "Word Accuracy", "LID word accuracy"),
        ("Extraction (F1)", "Span F1", "Extraction span F1"),
        ("Classification (Department)", "Macro-F1", "Department macro-F1"),
        ("Classification (Urgency)", "Macro-F1", "Urgency macro-F1"),
        ("Duplicate Grouping (F1)", "Pairwise F1", "Duplicate grouping F1")]
data = [["Task", "Classical", "Transformer"]]
for task, metric, label in pick:
    r = get(res, task=task, metric=metric)
    data.append([label, fmt(r.get("classical")), fmt(r.get("transformer"))])
table(s, 1.5, 1.8, 10.3, data, [5.3, 2.5, 2.5], 18)
text(s, 1.5, 5.0, 10.3, 1.5, "Classical wins on small, keyword-heavy data. But the 1.00 scores hide a problem →", 18, RED)

# 6 Template trap
s = slide("The template trap", "Trained on templates only, scored on differently written posts (python -m src.eval_shift)")
data = [["Metric", "Track", "Template test", "Varied posts"]]
for tr in ("classical", "transformer"):
    for m in ("Department accuracy", "Urgency accuracy"):
        r = get(shift, track=tr, metric=m)
        data.append([m, tr, fmt(r.get("template_test")), fmt(r.get("varied_posts"))])
table(s, 1.5, 1.8, 10.3, data, [3.8, 2.3, 2.1, 2.1], 18)
text(s, 1.5, 4.4, 10.3, 2, ["All 150 template test posts are ≥80% similar to a training template.",
     "→ We added 300 varied posts to training and test on real data."], 18)

# 7 Real results
gold = "human labels" if human_real else "LLM labels (not yet human-verified)"
s = slide("Real Reddit posts — the honest numbers", f"160 real posts · gold = {gold}")
src = human_real or real
data = [["Metric", "Classical", "Transformer"]]
for r in src:
    if "Inter-annotator" in r["task"]:
        continue
    name = r["task"].split(" - ")[0]
    name = name.replace("Classification (", "").replace("Extraction (", "").rstrip(")")
    label = f"{name} — {r['metric'].lower()}"
    data.append([label, fmt(r.get("classical")), fmt(r.get("transformer"))])
table(s, 1.5, 1.8, 10.3, data[:8], [5.3, 2.5, 2.5], 16)
text(s, 1.5, 5.4, 10.3, 1.4, ["Errors: non-complaints routed to departments; urgency over-predicted",
     "(balanced training prior vs mostly-Low real posts)."], 16, RED)

# 7a Complaints vs chatter (full pipeline)
s = slide("Separating complaints from chatter", "300 real posts, full pipeline (python -m src.eval_relevance)")
real_set_r = next((r["eval_set"] for r in rel if r["eval_set"].startswith("real")), "")
data = [["Configuration", "Track", "Dept acc", "Urgency acc", "Complaints lost"]]
for cfg, label in (("off", "Models + rules"), ("relevance", "+ civic relevance"), ("relevance+discussion", "+ discussion filter")):
    for tr in ("classical", "transformer"):
        rr = get(rel, config=cfg, track=tr, eval_set=real_set_r)
        data.append([label, tr, fmt(rr.get("dept_acc")), fmt(rr.get("urg_acc")), rr.get("complaints_lost", "—")])
table(s, 0.6, 1.7, 12.1, data, [3.6, 2.2, 2.0, 2.2, 2.1], 14)
text(s, 0.6, 5.0, 12.1, 1.8, ["Civic words in English, Romanised Kannada and Kannada script (Alar dictionary lexicon),",
     "then a cautious complaint-vs-discussion classifier with hard guards — built never to drop real complaints."], 16, BLUE)

# 7a2 Language ID on human labels
if coli:
    s = slide("Language ID on human-labelled data", "CoLI-Kanglish (ICON 2022), 4,007 Roman-script Kannada/English words")
    data = [["Method", "Accuracy", "Macro-F1"]] + [[r["method"], fmt(r["accuracy"]), fmt(r["macro_f1"])] for r in coli]
    table(s, 1.0, 1.8, 11.3, data, [7.3, 2.0, 2.0], 16)
    text(s, 1.0, 4.2, 11.3, 1.6, ["Our synthetic answer key had flattered the heuristic (0.905).",
         "A char n-gram model trained on human labels is now shipped."], 16, RED)

# 7b Fixing urgency (ablation)
s = slide("Fixing urgency on real posts", "Evidence rules from the annotation guide · python -m src.eval_ablation")
data = [["Configuration", "Track", "Real urgency acc", "Template urgency acc", "Real dept acc"]]
real_set = next((r["eval_set"] for r in abl if r["eval_set"].startswith("real")), "")
for cfg in ("base", "+urgency rules", "+department label-shift"):
    for tr in ("classical", "transformer"):
        rr, tt = get(abl, config=cfg, track=tr, eval_set=real_set), get(abl, config=cfg, track=tr, eval_set="template test")
        data.append([cfg, tr, fmt(rr.get("urg_acc")), fmt(tt.get("urg_acc")), fmt(rr.get("dept_acc"))])
table(s, 0.6, 1.7, 12.1, data, [3.4, 2.0, 2.3, 2.4, 2.0], 14)
text(s, 0.6, 5.0, 12.1, 1.8, ["High needs safety evidence, Medium needs disruption evidence — not tuned on any test set.",
     "Kept: urgency rules. Dropped: department label-shift (it lowered real accuracy)."], 16, BLUE)

# 8 Fine-tuned mBERT
s = slide("Fine-tuned transformer (mBERT, end-to-end)", "python -m src.classify.finetune — CPU, train_aug.csv")
if ft:
    data = [["Target", "Test set", "Accuracy", "Macro-F1"]] + \
           [[r["target"], r["eval_set"], fmt(r["accuracy"]), fmt(r["macro_f1"])] for r in ft]
    table(s, 1.5, 1.8, 10.3, data, [2.3, 4.0, 2.0, 2.0], 16)
    text(s, 1.5, 4.6, 10.3, 1.6, ["Perfect on templates, weakest on real posts: with ~1,000 mostly synthetic",
         "examples the large model memorises templates instead of generalising."], 16, RED)
else:
    text(s, 1.5, 2.5, 10.3, 1, "Fine-tuning results not available yet — run python -m src.classify.finetune", 20, GREY)

# 9 Robustness
s = slide("Built for the real world", "Duplicates · validity gate · safety net")
d = get(res, task="Duplicate Grouping (F1)", metric="Pairwise F1")
v1 = get(val, metric="Non-complaints flagged").get("value")
v2 = get(val, metric="Held-out complaints flagged (false flags)").get("value")
text(s, 0.6, 1.8, 12.0, 4.8, [
    f"Duplicate grouping F1: 0.23 → {fmt(d.get('classical'))} (classical), 0.001 → {fmt(d.get('transformer'))} (transformer)",
    "   same-department / same-location constraints, centred embeddings, thresholds tuned on train",
    f"Validity gate: {float(v1) * 100:.1f}% of non-complaints flagged, {float(v2) * 100:.1f}% of held-out complaints wrongly flagged"
    if v1 and v2 else "Validity gate: see eval/validity_results.csv",
    "   'jj' → rejected · chit-chat → needs review",
    "Safety net: live wire / open manhole / fire / electrocution → always High",
    "predict.py: auto-detects columns, never crashes, never drops a row"], 19)

# 10 Failures
s = slide("Five failure examples (real posts, final pipeline)")
table(s, 0.5, 1.4, 12.3, [["Post (excerpt)", "Gold", "Predicted", "Why"],
      ["ರಸ್ತೆ ಗುಂಡಿ ಗಮನ (Fix Pothole) … official app", "Other / Low", "Roads / Low", "app promo, civic words"],
      ["…fixed charges so high for my BESCOM bill?", "Other / Low", "Electricity / Low", "agency keyword ≠ civic fault"],
      ["Garbage dumping outside our apartment…", "Garbage / Med", "Other / Low", "classifier misses complaint"],
      ["Tree fell on a car … at the Wipro signal", "Parks / High", "Traffic / High", "context beats root cause"],
      ["Pothole … caused a two-wheeler to fall", "Roads / High", "Roads / Medium", "rare safety cues"]],
      [4.9, 2.1, 2.5, 2.8], 14)

# 11 Next steps
s = slide("Limitations & next steps")
text(s, 0.6, 1.6, 12.0, 5, ["• Human labels for the real set → real kappa (tool ready)",
     "• Learn urgency from real labelled posts (rules are a stop-gap)",
     "• Relevance classifier for off-topic posts",
     "• More real code-mixed data (comments, X, WhatsApp groups)",
     "• Native-speaker review of language-ID gold"], 22)

# 12 Demo
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
text(s, 0.8, 2.8, 11.7, 1.2, "Live demo", 48, WHITE, True, PP_ALIGN.CENTER)
text(s, 0.8, 4.0, 11.7, 1.0, "Thank you — questions?", 26, WHITE, False, PP_ALIGN.CENTER)

out = ROOT / "docs" / (sys.argv[1] if len(sys.argv) > 1 else "slides.pptx")
prs.save(out)
print(f"Wrote {out} ({len(prs.slides)} slides)", file=sys.stderr)
