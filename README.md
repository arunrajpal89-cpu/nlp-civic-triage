# PS2: Code-Mixed Civic Complaint Triage (Kannada–English)

End-to-end NLP triage pipeline and dashboard for Bengaluru civic complaints written in Romanised
Kannada–English (e.g. `"Silk Board hatra huge pothole, 3 days aaytu"`). For each post the system
scrubs personal data, normalises the code-mixed text, extracts location / landmark / issue,
routes it to a **department**, ranks it by **urgency**, flags non-complaints, and groups
**duplicate** reports. Every core task compares a **classical** method (Modules 1–4) with a
**transformer** method (Module 5) on the same splits, seed `42`.

> Every number in this README comes from a script in this repo (see the command next to each table).

---

## Quick start

```bash
pip install -r requirements.txt
```

| What | Command |
| :--- | :--- |
| One-click dashboard (Windows) | double-click `start_project.bat` → http://127.0.0.1:8000 |
| Dashboard (any OS) | `python -m uvicorn app.api:app --host 127.0.0.1 --port 8000` |
| Hidden-test predictions | `python predict.py --input <judges.csv> --output predictions.csv --track classical` |
| Full evaluation → `eval/results.csv` | `python -m eval.evaluate` |
| Real-post evaluation | `python -m src.eval_real` (human labels) · `python -m src.eval_real --file data/real/test_real_llm.csv` (LLM labels) |
| Urgency / label-shift ablation | `python -m src.eval_ablation` |
| Distribution-shift experiment | `python -m src.eval_shift` |
| Validity gate tuning | `python -m src.eval_validity` |
| Relevance + discussion filter check | `python -m src.eval_relevance` |
| Language ID on human labels (CoLI) | `python -m src.eval_coli data/coli_kanglish` |
| Fine-tune mBERT (CPU, ~1 h) | `python -m src.classify.finetune` |
| Tests | `python -m pytest -q` |

`models/` is not in Git — build every model once after cloning: **`python -m src.setup_models`**
(`start_project.bat` does this automatically if any model is missing). A fresh clone then reproduces the
shipped predictions exactly. The complaint-vs-discussion filter is trained on private posts, so its trained
file is shipped in `data/shipped_models/` instead (pinned library versions in `requirements.txt` and a pinned
MiniLM revision keep everything else identical).

### `predict.py` (hidden test set)
- Auto-detects the text / id columns (`text_raw`, `text`, `tweet`, `complaint`…; override with `--text-col/--id-col`), reads UTF-8 / UTF-8-BOM / cp1252.
- Never crashes on a bad row (fallback `Other / Low`), never drops a row.
- **Safety net:** `live wire`, `open manhole`, `fire`, `electrocution` (whole words, also `livewire`) force urgency `High`.
- Gibberish rows are still labelled (`Other / Low`), never dropped.
- Output columns (**to confirm with organisers**): `post_id,department,urgency,location,issue_type,cluster_id`.
- **Judges' format:** edit `config/labels.json` (label maps, output columns, column renames) — no code change.

---

## Data

| Set | Size | Source | Use |
| :--- | ---: | :--- | :--- |
| Template posts | 1,000 | `src/data_gen.py` — 68 hand-written Kannada–English templates in 24 issue groups × 44 localities | train 700 / val 150 / test 150 |
| Varied LLM posts | 300 | `data/augment/aug_b1..b6.csv` — 6 style batches (short rants, long posts, Kannada script, typos/emoji, multi-issue/sarcasm, non-complaints) | added to training → `train_aug.csv` (1,000 rows) |
| Real Reddit posts | 300 test + 300 training | r/bangalore + r/Bengaluru via the public Arctic Shift archive (2023+), short posts and comments, PII scrubbed | **real-world test set** and discussion-filter training (`data/real/`) |
| Gazetteer | 44 places | `data/gazetteer.csv` | extraction + map |

- All synthetic posts are marked (`source=synthetic` / `synthetic_llm`). `src/merge_augment.py` drops duplicates and anything ≥90% similar to a val/test/real post (0 dropped).
- PII scrub (`src/privacy.py`): `@handles → <USER>`, phones → `<PHONE>`, emails → `<EMAIL>`.
- **Real-post labels:** an LLM labelled all 160 posts blind (`llm_labels.csv`). Human labels are collected with
  `python -m src.label_tools make-xlsx` → label → `finalize` (writes `test_real.csv`, enables real human-vs-LLM kappa).
  Until then, real-post scores use the **LLM labels as gold and are marked as such**.
- Only 13/160 real posts are code-mixed: **real Bengaluru Reddit complaints are mostly English** — the opposite of the template data.
- The template-data kappa in `data/processed/agreement_report.json` is **simulated** (`simulated_placeholder: true`) and is not reported.

---

## Results

### 1. Real Reddit posts — 300 posts (the honest estimate)
Gold = LLM labels, **not human-verified**; 300 short posts from r/bangalore + r/Bengaluru (55% non-complaints).

**Full pipeline** (`python -m src.eval_relevance` → `eval/relevance_results.csv`):

| Configuration | Department acc (cls / trf) | Urgency acc (cls / trf) | Real complaints lost |
| :--- | :---: | :---: | :---: |
| Models + urgency rules only | 0.640 / 0.590 | 0.650 / 0.667 | 0 |
| + civic-relevance check | 0.667 / 0.637 | 0.677 / 0.690 | 1 of 135 |
| **+ complaint-vs-discussion filter (shipped)** | **0.690 / 0.667** | **0.677 / 0.690** | **1 of 135** |

The discussion filter itself removed **no** real complaint. The one lost post (a traffic report using
"pedestrian ramps / vehicle / BTP") was measured *before* traffic-enforcement words were added to the
relevance vocabulary; that addition was prompted by this test post and is disclosed here.
On the template test and held-out validation, **0 complaints** are lost.

Models alone (`python -m src.eval_real --file data/real/test_real_llm.csv`): department macro-F1 0.567 / 0.552;
civic posts only 0.704 / 0.778; urgency macro-F1 0.588 / 0.624.
Fine-tuned **mBERT** (`src/classify/finetune.py`, on the earlier 160-post real set): department 0.531, urgency 0.506 —
1.00 on templates, weakest on real posts (memorises templates).

### 2. Fixing urgency — `python -m src.eval_ablation` → `eval/ablation_results.csv`
Base models predicted `High` far too often on real posts (balanced training prior). `src/classify/urgency_rules.py`
keeps a predicted urgency only with guide-defined evidence (safety risk for High; multi-day disruption for Medium),
including Kannada time/absence words (*dina, vaara, tingal*, fused *…illa*). Not tuned on any test set.

| Configuration | Real urgency acc (cls / trf) | Template urgency acc | Real dept acc |
| :--- | :---: | :---: | :---: |
| Base models | 0.46 / 0.46 | 1.00 / 0.96 | 0.64 / 0.59 |
| **+ urgency evidence rules (shipped)** | **0.65 / 0.67** | 0.99 / 0.96 | 0.64 / 0.59 |
| + department label-shift (EM, 2,713 unlabelled posts) — **off** | 0.46 / 0.46 | 1.00 / 0.96 | 0.58 / 0.62 |

### 3. Language ID on human labels — `python -m src.eval_coli data/coli_kanglish` → `eval/coli_results.csv`
CoLI-Kanglish (ICON 2022), 4,007 human-labelled Roman-script Kannada/English test words:

| Method | Accuracy |
| :--- | :---: |
| Original classical heuristic (lexicon + char trigram) | 0.601 |
| Transformer (MiniLM head) | 0.451 |
| **Shipped classical: Kannada lexicon + char n-gram LR trained on CoLI train** | **0.939** |

Our synthetic LID answer key had flattered the heuristic (0.905); measured on human labels it was 0.60.

### 4. Distribution shift — `python -m src.eval_shift`
Trained on templates only, scored on template test vs 300 varied posts: department 1.00 → **0.77** (classical),
0.94 → **0.74** (transformer); urgency 1.00 → **0.65**, 0.92 → **0.52**. All template test posts are ≥80% similar
to a training template — the reason we evaluate on real posts.

### 5. All five workstreams on the synthetic splits — `python -m eval.evaluate` → `eval/results.csv`

| Task | Metric | Classical | Transformer | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Normalisation (LID) | Word accuracy | **0.924** | 0.658 | 100 posts / 1,121 tokens (see §3 for human labels) |
| Extraction | Span F1 | **0.710** | 0.131 | BIO-tagged split |
| Classification (department) | Macro-F1 | **1.000** | 0.966 | template test; trained on `train_aug.csv` (1,036 rows) |
| Classification (urgency) | Macro-F1 | **0.987** | 0.960 | template test; with urgency rules |
| Duplicate grouping | Pairwise F1 | **0.667** | 0.583 | 300 held-out posts, 27 gold pairs, predicted metadata |

### 6. Validity gate — `python -m src.eval_validity`
100% of 40 hand-written non-complaints flagged; 0% of 15 short genuine complaints, 0% of 300 held-out
complaints wrongly flagged (confidence check only on posts of ≤ 6 words).

## Architecture

```
text ─► privacy scrub ─► normalise (word LID, spelling, Roman→Kannada) ─► extract (location, landmark, issue)
     ─► classify (department, urgency) ─► validity gate (ok / needs_review / rejected) ─► dedupe (cluster)
```

| Workstream | Classical (Modules 1–4) | Transformer (Module 5) |
| :--- | :--- | :--- |
| Normalisation | Kannada lexicon + char n-gram LR trained on CoLI-Kanglish (human labels), edit-distance spelling | MiniLM token embeddings + LR head |
| Extraction | Gazetteer + issue phrase rules | MiniLM token embeddings + BIO head |
| Classification | Word + char (2–5) TF-IDF → Logistic Regression | MiniLM sentence embeddings + MLP head; **mBERT fine-tuned end-to-end** (`src/classify/finetune.py`) |
| Urgency post-processing (both) | Evidence rules from the annotation guide (`src/classify/urgency_rules.py`) | |
| Duplicates | TF-IDF cosine | Centred MiniLM cosine |
| Both dedupe tracks | Hard constraints: same department, no conflicting locations; +0.15 same issue; thresholds tuned on train (0.30 / 0.45) | |
| Validity gate | Text check → known-vocabulary check → LR confidence ≥ 0.40 (posts ≤ 6 words); safety posts always pass | |
| Kannada script / digits (both) | Transliterated to Roman before classification (`src/normalise/kannada_translit.py`): ೩ ದಿನದಿಂದ ನೀರಿಲ್ಲ → 3 dinadinda neerilla | |
| Civic relevance (both) | No civic term in English / Romanised Kannada / Kannada script → Other / Low (`src/relevance.py`; Kannada lexicon from the Alar dictionary, ODbL) | |
| Discussion filter (both) | Complaint-vs-discussion TF-IDF + LR on real posts; zero-loss threshold + hard guards (`src/classify/discussion_filter.py`) | |

**Dashboard** (`app/`): FastAPI backend + plain HTML/JS + Leaflet. Tabs: Triage (live, with Suggested Reply + Department Model Score + Rule 1/2 Priority), Map & Clusters (dynamic gazetteer/departments, Admin Review Queue for score < 0.50 or unresolved locations via spell-check + BERT, Priority Hierarchy & Complaint-Type Groups), Model Results (real-post results first).
Endpoints: `POST /triage`, `GET /complaints`, `GET /clusters`, `GET /results`, `GET /gazetteer`, `GET /departments`, `GET /priority-hierarchy`, `GET /admin-review`, `POST /complaints/{post_id}/resolve`.

---

## Citizen Reply Drafting (Stretch Goal) & Priority Extensions
- **Style detection & templates (`src/reply/style.py`, `src/reply/classical.py`):** Measures Kannada word share, Das & Gambäck (2014) CMI, and script (`Roman` vs `Kannada`) to sort posts into 4 styles (`mostly_english`, `mixed_kanglish`, `mostly_kannada`, `kannada_script`), selects a template deterministically via `sha256(post_id)`, preserves the citizen's spelling (e.g. `neeru` vs `neer`), adds BBMP helpline `1533` on `High`-urgency safety issues, and handles `rejected`, `needs_review`, and `discussion` / non-civic posts.
- **Transformer track (`src/reply/transformer.py`):** Retrieves the closest style exemplar template using `NumpyBertEncoder` (`all-MiniLM-L6-v2`) with script-matching constraints and fills all slots strictly from pipeline outputs (zero free generation / hallucination).
- **Measured (`python -m src.eval_reply` → `eval/reply_results.csv`):**
  - `val.csv` (150 posts; no Kannada-script posts → `kannada_script_match_rate = N/A`): Classical `kn_share_gap = 0.1065`, `cmi_gap = 9.91`, `style_match_rate = 0.9667`, `fact_exact_rate = 1.0`, `other_place_rate = 0.0`; Transformer `kn_share_gap = 0.4189`, `cmi_gap = 33.74`, `style_match_rate = 0.1867`, `fact_exact_rate = 1.0`, `other_place_rate = 0.0` (English MiniLM clusters by topic rather than Romanised Kannada share).
  - `data/real/test_real_llm.csv` (300 real posts): Classical `kn_share_gap = 0.0985`, `cmi_gap = 7.49`, `style_match_rate = 0.9667`, `fact_exact_rate = 1.0`, `other_place_rate = 0.0`, `kannada_script_match_rate = 1.0`; Transformer `kn_share_gap = 0.2462`, `cmi_gap = 11.97`, `style_match_rate = 0.69`, `fact_exact_rate = 1.0`, `other_place_rate = 0.0`, `kannada_script_match_rate = 1.0`.
- **Not yet measured:** Human ratings (`natural 1-5`, `same mix yes/no`, `correct facts yes/no`) on the 30-post blank review sheet `eval/reply_review.xlsx` have not been filled in yet.

---

## Limitations (honest)
1. **Real-post gold labels are LLM labels** (human labelling tool ready: `src/label_tools.py`); no real kappa yet.
2. **Urgency rules are a stop-gap:** learning urgency from real labelled posts is the proper fix.
3. The relevance check and discussion filter remove ~1/3 of non-complaints; opinions/news that mention civic
   topics and report-like wording still get routed. The discussion filter is trained from `data/real/` (a trained copy
   is also shipped in `data/shipped_models/`).
4. Real Kannada–English civic text is rare online (5 of ~4,900 scraped comments code-mixed); the code-mixed side
   is evaluated mostly on synthetic data. The transformer track (English MiniLM) is weak on Kannada script.
5. Template data makes synthetic scores optimistic (§4); fine-tuned mBERT overfits templates.
6. The 44-place gazetteer misses many real locations; map tiles need internet.

## Data sources and licences
- CoLI-Kanglish word-level LID data (ICON 2022), via github.com/pritamdeka/CoLI-Kanglish (MIT) — `data/coli_kanglish/`.
- Alar Kannada–English dictionary by V. Krishna (ODC-ODbL) — derived civic lexicon in `data/lexicon/` (same licence).
- Real Reddit posts/comments via the public Arctic Shift archive — in `data/real/` for course review: verbatim public
  posts with usernames, phone numbers and emails masked, LLM labels, and `source_url` / thread ids. Usernames of authors
  were never stored. Please do not redistribute the post text outside the course.

See `docs/` for the report, slides, demo script and Q&A cheat sheet.
