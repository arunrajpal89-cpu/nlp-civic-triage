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
| Fine-tune mBERT (CPU, ~1 h) | `python -m src.classify.finetune` |
| Tests | `python -m pytest -q` |

`models/` is not in Git — train once after cloning: `python -m src.classify.train_eval --train-file train_aug.csv`
(`start_project.bat` does this automatically if the model is missing).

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
| Template posts | 1,000 | `src/data_gen.py` — ~160 hand-written Kannada–English templates × 44 localities | train 700 / val 150 / test 150 |
| Varied LLM posts | 300 | `data/augment/aug_b1..b6.csv` — 6 style batches (short rants, long posts, Kannada script, typos/emoji, multi-issue/sarcasm, non-complaints) | added to training → `train_aug.csv` (1,000 rows) |
| Real Reddit posts | 160 | r/bangalore + r/Bengaluru via the public Arctic Shift archive (2023+), short posts only, PII scrubbed | **real-world test set** (`data/real/`, not in Git) |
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

### 1. Real Reddit posts (the honest estimate) — `python -m src.eval_real --file data/real/test_real_llm.csv`
Gold = LLM labels, **not human-verified**; 160 posts, 45% of them non-complaints. Final system (urgency evidence rules on).

| Metric | Classical | Transformer (MiniLM) | mBERT fine-tuned* |
| :--- | :---: | :---: | :---: |
| Department accuracy | **0.6625** | 0.6188 | 0.5312 |
| Department macro-F1 | **0.5933** | 0.5543 | 0.3928 |
| Department accuracy, civic posts only (88) | **0.7386** | 0.7273 | — |
| Department accuracy with validity gate (flagged → Other) | **0.6875** | 0.6375 | — |
| Urgency accuracy | 0.6312 | **0.6500** | 0.5062 |
| Urgency macro-F1 | 0.6387 | **0.6640** | 0.3812 |

\*`python -m src.classify.finetune` (`eval/finetune_results.csv`): end-to-end mBERT, 3 epochs on CPU, no urgency rules.
It scores 1.00 on the template test but is the weakest track on real posts — with ~1,000 mostly synthetic
examples the large model memorises templates instead of generalising.

### 2. Fixing urgency — `python -m src.eval_ablation` → `eval/ablation_results.csv`
Both tracks predicted `High` ~4× too often on real posts (balanced training prior vs mostly-Low reality).
`src/classify/urgency_rules.py` keeps a predicted urgency only when the text contains evidence for it,
using the annotation guide's definitions (High = safety risk / many people affected; Medium = disruption
lasting days). Not tuned on any test set (gaps were checked on the validation split).

| Configuration | Real urgency acc (cls / trf) | Template urgency acc (cls / trf) | Real dept acc (cls / trf) |
| :--- | :---: | :---: | :---: |
| Base models | 0.41 / 0.43 | 1.00 / 0.98 | 0.66 / 0.62 |
| **+ urgency evidence rules (shipped)** | **0.63 / 0.65** | 0.99 / 0.97 | 0.66 / 0.62 |
| + department label-shift (EM on 2,713 unlabelled real posts) | 0.41 / 0.43 | 1.00 / 0.98 | 0.49 / 0.64 |

Department label-shift is **off by default** (`PRIOR_SHIFT=1` enables it): EM collapsed towards "Other" and
lowered classical accuracy.

### 3. Distribution shift — `python -m src.eval_shift`
Models trained on templates only (no post-processing), scored on template test vs the 300 varied posts:

| Metric | Classical: template → varied | Transformer: template → varied |
| :--- | :---: | :---: |
| Department accuracy | 1.00 → **0.77** | 0.94 → **0.74** |
| Urgency accuracy | 1.00 → **0.65** | 0.92 → **0.52** |

All 150 template test posts are ≥80% similar to a training template once place names are masked —
which is why we added varied training data and evaluate on real posts.

### 4. All five workstreams on the synthetic splits — `python -m eval.evaluate` → `eval/results.csv`

| Task | Metric | Classical | Transformer | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Normalisation (LID) | Word accuracy | **0.9045** | 0.6450 | 100 posts / 1,121 tokens; gold reviewed per word type |
| Extraction | Span F1 | **0.7099** | 0.1310 | BIO-tagged split (P 0.67/0.25, R 0.75/0.09) |
| Classification (department) | Macro-F1 | **1.0000** | 0.9469 | template test; trained on `train_aug.csv` |
| Classification (urgency) | Macro-F1 | **0.9865** | 0.9666 | template test; with urgency rules |
| Duplicate grouping | Pairwise F1 | **0.6667** | 0.5833 | 300 held-out posts, 27 gold pairs, predicted metadata (P 0.83/0.67, R 0.56/0.52) |

### 5. Validity gate — `python -m src.eval_validity`
| Metric | Value |
| :--- | :---: |
| Non-complaints flagged (40 hand-written: gibberish, chit-chat, spam) | 100% |
| Short genuine complaints wrongly flagged (15) | 0% |
| Held-out complaints wrongly flagged (300) | 0% |
| Real civic posts wrongly flagged (88, LLM-labelled) | 0% |

The confidence layer is applied only to posts of ≤ 6 words: on long real posts the model's confidence
barely separated complaints from non-complaints (it flagged ~half of real complaints).

## Architecture

```
text ─► privacy scrub ─► normalise (word LID, spelling, Roman→Kannada) ─► extract (location, landmark, issue)
     ─► classify (department, urgency) ─► validity gate (ok / needs_review / rejected) ─► dedupe (cluster)
```

| Workstream | Classical (Modules 1–4) | Transformer (Module 5) |
| :--- | :--- | :--- |
| Normalisation | Kannada lexicon + char-trigram LID, edit-distance spelling | MiniLM token embeddings + LR head |
| Extraction | Gazetteer + issue phrase rules | MiniLM token embeddings + BIO head |
| Classification | Word + char (2–5) TF-IDF → Logistic Regression | MiniLM sentence embeddings + MLP head; **mBERT fine-tuned end-to-end** (`src/classify/finetune.py`) |
| Urgency post-processing (both) | Evidence rules from the annotation guide (`src/classify/urgency_rules.py`) | |
| Duplicates | TF-IDF cosine | Centred MiniLM cosine |
| Both dedupe tracks | Hard constraints: same department, no conflicting locations; +0.15 same issue; thresholds tuned on train (0.30 / 0.45) | |
| Validity gate | Text check → known-vocabulary check → LR confidence ≥ 0.40 (posts ≤ 6 words); safety posts always pass | |

**Dashboard** (`app/`): FastAPI backend + plain HTML/JS + Leaflet. Tabs: Triage (live), Map & Clusters
(**model predictions**, one bubble per locality sized by complaints and coloured by the most urgent one; unlocated complaints not plotted), Model Results (real-post results first).
Endpoints: `POST /triage`, `GET /complaints`, `GET /clusters`, `GET /results`.

---

## Limitations (honest)
1. **Real-post gold labels are LLM labels** until the human labelling step is done; no real kappa yet.
2. **Urgency rules are a stop-gap:** they constrain the classifier with guide definitions; learning urgency from real labelled posts is the proper fix.
3. Real posts are 45% non-complaints; the validity gate catches gibberish and chit-chat, not on-topic-sounding off-topic posts.
4. Template data makes synthetic scores optimistic (Section 3). The fine-tuned mBERT overfits templates.
5. LID gold was originally generated by the classical model; reviewed per word type (AI-assisted), not by native speakers.
6. Only 13/160 real posts are code-mixed; the gazetteer covers 44 places, so many real posts have no mapped location.
7. LinCE/GLUECoS have no Kannada–English; the loader exists (`src/benchmarks.py`) but is unused. Map tiles need internet.

See `docs/` for the report, slides, demo script and Q&A cheat sheet.
