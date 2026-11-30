# Complete Workflow — PS2 Code-Mixed Civic Complaint Triage

This document maps **every stage of every workstream**: what goes in, what each step does, what comes out,
which file does it, and how unusual inputs are handled. Every example output below was produced by the
real code (traced with the shipped models).

---

## 0. The big picture

```
                        OFFLINE (build time)                                   ONLINE (per post)
 ┌──────────────────────────────────────────────┐      ┌──────────────────────────────────────────────────────────┐
 │ WS1 DATA                                      │      │ Entry points:  dashboard POST /triage  ·  predict.py CSV  │
 │  templates → noise → splits (synthetic)       │      │                                                          │
 │  + 336 varied LLM posts (augment)             │      │  raw text                                                │
 │  + 600 real Reddit posts (test / silver)      │      │   │ 1. privacy scrub      (handles, phones, emails)        │
 │  + CoLI-Kanglish (human LID labels)           │      │   │ 2. Kannada → Roman    (script + digits)                │
 │  + Alar dictionary (Kannada civic words)      │      │   │ 3. WS2 normalise      (LID, spelling, slang, script)   │
 │  + gazetteer (44 Bengaluru places)            │      │   │ 4. WS3 extract        (location, landmark, issue)      │
 │                                               │      │   │ 5. WS4 classify       (department, urgency)            │
 │ setup_models: trains every model in order     │─────▶│   │ 6.    urgency evidence rules                           │
 │  (LID, LID head, NER head, classifiers,       │      │   │ 7.    civic relevance  → Other if no civic word         │
 │   discussion filter)                          │      │   │ 8.    discussion filter→ Other if opinion/news/petition │
 └──────────────────────────────────────────────┘      │   │ 9.    validity gate    (ok / needs_review / rejected)   │
                                                        │   │10. WS5 dedupe / map   (cluster, priority, map bubble)  │
                                                        │   │11. predict.py only:   safety net → label mapping → CSV │
                                                        │   ▼                                                      │
                                                        │  department · urgency · location · landmark · issue ·    │
                                                        │  cluster · status · civic_relevant · civic_discussion    │
                                                        └──────────────────────────────────────────────────────────┘
```

**Orchestrator:** `src/pipeline.py` → `triage(text, track)` runs steps 1–9 for one post. `track` is `classical`
(default, shipped) or `transformer`. Step 10 runs in `app/api.py` (dashboard) and `predict.py` (batch).

### Stage map

| # | Stage | Workstream | File | Input | Output |
|---|---|---|---|---|---|
| 1 | Privacy scrub | WS1/WS2 | `src/privacy.py` | raw text | text with `<USER>`, `<PHONE>`, `<EMAIL>` |
| 2 | Kannada script → Roman | WS2 | `src/normalise/kannada_translit.py` | scrubbed text | Roman text, Kannada digits → 0–9 |
| 3 | Normalise | WS2 | `src/normalise/classical.py` / `transformer.py` | scrubbed text | `lang_tags`, `text_clean`, `kannada_translit` |
| 4 | Extract | WS3 | `src/extract/classical.py` / `transformer.py` | scrubbed text | `location`, `landmark`, `issue_type` |
| 5 | Classify | WS4 | `src/classify/classical.py` / `transformer.py` | cleaned text | `department`, `urgency` |
| 6 | Urgency rules | WS4 | `src/classify/urgency_rules.py` | text + predicted urgency | evidence-checked urgency |
| 7 | Civic relevance | WS4 | `src/relevance.py` | scrubbed text | civic terms (none → Other / Low) |
| 8 | Discussion filter | WS4 | `src/classify/discussion_filter.py` | scrubbed text | discussion? (yes → Other / Low) |
| 9 | Validity gate | WS4 | `src/validity.py` | scrubbed text | `status`, `status_reason`, `confidence` |
| 10 | Dedupe + map | WS5 | `src/dedupe/*.py`, `app/api.py` | all records | `cluster_id`, priority, map bubbles |
| 11 | Safety net + label mapping | WS5 | `predict.py`, `config/labels.json` | final rows | judges' CSV |

---

## WS1 — Data

**Goal:** build every dataset the other workstreams train and test on, without leaking test data and without
storing personal data.

### 1.1 Synthetic template posts (`src/data_gen.py`, run by `python -m src.data_prep`)
| Step | What happens | Output |
|---|---|---|
| 1 | 68 hand-written Kannada–English templates in 24 issue groups, each group tied to a department, urgency and issue (e.g. *"{loc} hatra huge pothole ide bikes biddhogthave"* → Roads / High / deep pothole) | template list |
| 2 | Each post fills a template with one of 44 Bengaluru localities and a landmark | 1,000 posts, balanced: ~125 per department, 1/3 per urgency |
| 3 | Noise injection: typos, missing vowels, slang, emoji, mixed casing; some posts get fake phones/handles | realistic messiness |
| 4 | **Privacy scrub** on every post (`<USER>`, `<PHONE>`, `<EMAIL>`) | no personal data stored |
| 5 | BIO tags for 200 posts (`B-LOCATION`, `I-LANDMARK`, `B-ISSUE` …) built from the known slot positions | `data/processed/bio_tagged.jsonl` (WS3 gold) |
| 6 | 100-post word-level LID set | `data/processed/lid_eval_100.jsonl` (WS2 gold; reviewed per word type) |
| 7 | Simulated double-labelling of 200 posts → kappa (marked `simulated_placeholder: true`, **not reported**) | `agreement_report.json` |
| 8 | Stratified 70/15/15 split, seed 42 | `data/splits/train.csv` 700 · `val.csv` 150 · `test.csv` 150 |

### 1.2 Varied LLM posts (`data/augment/aug_b1..b7.csv` → `src/merge_augment.py`)
| Step | What happens |
|---|---|
| 1 | 7 style batches: short rants, long posts, Kannada script, typos/emoji, multi-issue/sarcasm, non-complaints, Kannada digits & number words (*eradu / mooru dina*) — 336 posts |
| 2 | Validation: exact header, allowed labels, no duplicates |
| 3 | **Leak guard:** drop any post ≥ 90% similar to a val, test or real-test post (0 dropped) |
| 4 | Tag `source=synthetic_llm`, append to train → **`data/splits/train_aug.csv` (1,036 rows)** — the training file the shipped models use |

### 1.3 Real Reddit data (`data/real/`)
| Step | File | What happens |
|---|---|---|
| 1 | (external agent) | 3,196 posts from r/bangalore and r/Bengaluru via the public Arctic Shift archive (2023+) |
| 2 | `src/fetch_comments.py` | reply comments under civic posts (~4,900), polite rate limit, **no usernames stored**, PII scrubbed, test threads excluded |
| 3 | `src/build_label_sheet.py` | short text rule (title + body if ≤ 60 words, else title), complaint-likeness ranking, 15% off-topic kept → 160 test posts |
| 4 | `src/build_real_sets.py` | **thread-disjoint** split: +140 test posts (→ 300) and 300 silver training posts |
| 5 | LLM labelling | department + urgency per post (`llm_labels*.csv`, `silver_labels_part*.csv`) |
| 6 | `src/label_tools.py` | Excel sheet with dropdowns for **human** labels (`make-xlsx` → `finalize`) → real kappa |
| 7 | `src/check_real.py` | validates columns, labels, PII, duplicates, balance |

### 1.4 External resources
| Resource | Licence | Used for |
|---|---|---|
| CoLI-Kanglish (ICON 2022), 19k human-labelled words | MIT (mirror) | training + evaluating LID (WS2) |
| Alar Kannada–English dictionary | ODbL | 37 verified Kannada civic words + Romanised spellings (relevance) |
| Gazetteer `data/gazetteer.csv` | project | 44 localities with lat/lon + spelling aliases (WS3, map) |

### 1.5 Label scheme (`data/annotation_guide.md`)
- **Departments (8):** Roads · Water supply · Drainage · Electricity and streetlights · Garbage and sanitation · Traffic · Parks · Other
- **Urgency:** High = safety risk or many people affected · Medium = service disrupted > 2 days · Low = minor / cosmetic / not a complaint
- **Tie-breaks:** root cause wins (tree on power line → Electricity); two issues → the more dangerous one.

---

## WS2 — Normalisation

**Goal:** turn messy code-mixed text into something the classifier understands, and tag each word's language.

### 2.1 Classical track (shipped) — `src/normalise/classical.py`

| Step | Rule | Example |
|---|---|---|
| 1 | **Kannada script → Roman** (`to_roman`): consonant + vowel sign mapping, inherent *a*, virama, anusvara (*m* before p/b/m) , Kannada digits ೦–೯ → 0–9 | `೩ ದಿನದಿಂದ ನೀರಿಲ್ಲ` → `3 dinadinda neerilla` |
| 2 | Split on spaces; placeholders `<USER>/<PHONE>/<EMAIL>` kept and tagged `other` | `<USER>` → other |
| 3 | Strip leading/trailing punctuation; pure-symbol tokens (emoji) → `other` | `🙏` → other |
| 4 | **Spelling repair:** words > 4 letters not in the vocabulary → nearest known word within edit distance ≤ 2, highest frequency wins; short words are never "corrected" | `pothol` → `pothole`; `call` stays `call` |
| 5 | **Language ID per word**, in order: (a) no letters / placeholder → `other` · (b) Kannada slang lexicon (~70 words: *hatra, illa, neeru, aaytu*…) → `kn` · (c) ≤ 2 letters or no vowel → `other` (`jj`, `xyz`) · (d) **char n-gram model trained on human-labelled CoLI-Kanglish** → `en`/`kn` · (e) fallback: English vocabulary / char-trigram likelihood | `hatra` → kn, `pothole` → en, `jj` → other |
| 6 | **Slang → English gloss** for the classifier (`text_clean`) | `hatra` → *near*, `aaytu` → *happened*, `illa` → *no* |
| 7 | **Roman → Kannada script** for display (`kannada_translit`) | `hatra` → ಹತ್ತಿರ |

Output: `{"text_clean", "lang_tags": [(word, en|kn|other)…], "kannada_translit"}`

### 2.2 Transformer track — `src/normalise/transformer.py`
Same steps 1–4 and 6–7; step 5 uses **MiniLM token embeddings + a logistic-regression head** trained on the
classical tagger's tags (silver labels). If the head file is missing it falls back to the classical tagger.

### 2.3 Real trace
```
INPUT     Silk Board hatra huge pothole, bikes skid aagthive, 3 days aaytu @BBMPCOMM call 9876543210
privacy   Silk Board hatra huge pothole, bikes skid aagthive, 3 days aaytu <USER> call <PHONE>
lang_tags Silk/en Board/en hatra/kn huge/en pothole/en bikes/en skid/kn aagthive/kn 3/other days/en aaytu/kn <USER>/other call/en <PHONE>/other
clean     silk board near huge pothole bikes skid is happening 3 days happened <USER> call <PHONE>
kannada   silk board ಹತ್ತಿರ huge pothole bikes skid ಆಗುತ್ತಿದೆ 3 days ಆಯಿತು <USER> call <PHONE>
```
(Honest imperfection: *skid* is tagged `kn` — an unknown short English word the n-gram model misjudges.)

### 2.4 Metrics
| Benchmark | Classical | Transformer |
|---|---|---|
| CoLI-Kanglish, 4,007 human-labelled words | **0.939** (heuristic alone: 0.601) | 0.451 |
| Our 100-post LID set (1,121 tokens) | **0.924** | 0.658 |

---

## WS3 — Extraction

**Goal:** pull out *where* (location, landmark) and *what* (issue type).

### 3.1 Classical track (shipped) — `src/extract/classical.py`
| Step | Rule | Example |
|---|---|---|
| 1 | **Gazetteer match:** lower-cased text searched for every alias of 44 localities (whole words); first match wins | `silkboard`, `silk brd` → **Silk Board** |
| 2 | **Regex fallback** if no gazetteer hit: `near <Capitalised Words>` or `<Capitalised Words> hatra/alli/pakka` | `near Hosa Road` → Hosa Road |
| 3 | **Landmark regex:** bus stop, flyover, metro station, signal, circle, cross, main road, temple, school, hospital, market, bridge, underpass, park gate, junction, water tank | `…Koramangala school` → school |
| 4 | **Issue phrase matcher:** ordered phrase list → canonical issue (specific phrases first, e.g. *manhole lid broken* → open manhole) | `pothole` → pothole; `live wire` → live wire |

Output: `{"location", "landmark", "issue_type"}` (empty string when nothing found).

### 3.2 Transformer track — `src/extract/transformer.py`
MiniLM token embeddings → logistic-regression **BIO tagger** (trained on the 200 BIO-tagged posts) → spans decoded
into location / landmark / issue. If the tagger file is missing it falls back to the classical extractor.

### 3.3 Where the outputs go
- `location` → **map** (gazetteer lat/lon), **dedupe** (different locations never merge), **relevance guards**
- `issue_type` → **dedupe** (+0.15 similarity when equal), dashboard popups
- `landmark` → dashboard display

### 3.4 Real traces
```
live wire road mele bidde ide near Koramangala school  → location=Koramangala  landmark=school  issue=live wire
೩ ದಿನದಿಂದ ನೀರಿಲ್ಲ                                       → (no place / issue words the extractor knows)
```

### 3.5 Metrics (BIO-tagged synthetic split)
| | Precision | Recall | F1 |
|---|---|---|---|
| Classical | 0.674 | 0.750 | **0.710** |
| Transformer | 0.250 | 0.089 | 0.131 |

---

## WS4 — Classification (department + urgency) and the decision layer

**Goal:** route each post to a department and an urgency, and refuse to route posts that are not complaints.

### 4.1 Models
| Track | Features | Model | Training |
|---|---|---|---|
| **Classical (shipped)** | word 1–2-gram + char 2–5-gram TF-IDF on `text_clean` | best of Logistic Regression (C=1, C=3) / LinearSVC, chosen on validation macro-F1 | `train_aug.csv` (1,036) |
| Transformer | MiniLM sentence embedding (pinned revision) | MLP (128 hidden) | same |
| mBERT (experiment) | end-to-end fine-tuning, 3 epochs CPU | `src/classify/finetune.py` | same; not shipped (weakest on real posts) |

### 4.2 The decision layer — applied in this order (`src/pipeline.py`)
| Step | Rule | Effect | Example |
|---|---|---|---|
| A | **Model prediction** | department + urgency | petition post → Roads / High |
| B | **Urgency evidence rules** (`urgency_rules.py`): High kept only with safety evidence (live wire, manhole, fell, flood, accident, *bidd…*, gridlock, sewage mix, urgent…); Medium kept only with disruption evidence (no water, power cut, since, *n* days, *dina, vaara, tingal*, fused *…illa*); otherwise downgraded | fixes "High" over-prediction | petition: High → **Low** (no evidence) |
| C | **Civic relevance** (`relevance.py`): any civic term in English (base list + extra vocabulary), Romanised Kannada (*neeru, kasa, gundi, raste, charandi*…, stems like *neer*), or Kannada script (Alar lexicon stems) — or safety evidence | none → **Other / Low** | kittens post → Other / Low |
| D | **Discussion filter** (`discussion_filter.py`): TF-IDF + LR complaint-vs-discussion model trained on 238 real posts; threshold 0.28 = largest zero-loss cross-validation threshold minus a 0.05 margin; **never** fires on posts with safety, disruption or report evidence ("my area", "since", "please fix", "complained"…) | opinion / news / petition → **Other / Low** | petition → Other / Low |
| E | **Validity gate** (`validity.py`): (1) < 4 letters, mostly symbols, or 1–2 distinct letters → `rejected`; (2) no known word → `needs_review`; safety posts always `ok`; (3) posts ≤ 6 words with confidence < 0.40 → `needs_review` | status for the dashboard; `rejected` → Other / Low in predict.py | `jj` → rejected |
| — | Department label-shift (EM priors) | **off** (lowered real accuracy) | — |

### 4.3 Real traces through the decision layer
| Input | Model (A) | Urgency rules (B) | Relevance (C) | Discussion (D) | Validity (E) | **Final** |
|---|---|---|---|---|---|---|
| Silk Board hatra huge pothole, bikes skid… 3 days aaytu | Roads / Medium | Medium kept (evidence) | `pothole` | guarded → no | ok (0.65) | **Roads / Medium** |
| ೩ ದಿನದಿಂದ ನೀರಿಲ್ಲ | Water supply / Medium | Medium kept (*dina, illa*) | `neerilla`, ನೀರ | guarded → no | needs_review (short, 0.23) | **Water supply / Medium** (flagged for review) |
| live wire road mele bidde ide near Koramangala school | Electricity / High | High kept (safety) | `wire`, `road` | guarded → no | ok (safety) | **Electricity / High** |
| Bengaluru pothole fixing is an urban MGNREGA, sign this petition | Roads / High | High → Low (no evidence) | `pothole` | **discussion** | ok | **Other / Low** |
| 2 tiny kittens need a home! | Other / Low | — | **none** | — | needs_review | **Other / Low** |
| jj | Traffic / Low | — | none | — | **rejected** | **Other / Low** |

### 4.4 Metrics
| Test set | Classical | Transformer |
|---|---|---|
| Department / urgency macro-F1, template test | 1.000 / 0.987 | 0.966 / 0.960 |
| **Real posts (300), department, full pipeline** | **0.690** | 0.667 |
| **Real posts (300), urgency, full pipeline** | 0.677 | **0.690** |
| Real urgency without evidence rules | 0.46 | 0.46 |
| Real complaints removed by C+D | 1 / 135 | 1 / 135 |
| Template-trained → varied posts (shift) | dept 1.00 → 0.77 | dept 0.94 → 0.74 |

---

## WS5 — Duplicates, dashboard and batch prediction

### 5.1 Duplicate grouping — `src/dedupe/classical.py`, `transformer.py`
| Step | Rule |
|---|---|
| 1 | Similarity matrix: TF-IDF cosine (classical) or **centred** MiniLM cosine (transformer — centring removes the ~0.78 baseline similarity of unrelated posts) |
| 2 | Hard constraints: different department → 0; both have locations and they differ → 0 |
| 3 | +0.15 when issue types match (capped at 1.0) |
| 4 | Connected components above the threshold (0.30 classical / 0.45 transformer, tuned on train with predicted metadata) → `cluster_id` |
| Metric | Pairwise F1 on 300 held-out posts (27 gold pairs): **0.667** classical, 0.583 transformer (was 0.23 / 0.001) |

### 5.2 Dashboard — `app/api.py` + `app/static/`
| Endpoint / tab | What it does |
|---|---|
| `POST /triage` (Triage tab) | runs `triage()`; rejected posts skip duplicate search; otherwise finds up to 5 similar existing complaints (same constraints) → banner for `rejected` / `needs_review` |
| `GET /complaints` | held-out posts with **model predictions** (gold kept as `gold_*`), gazetteer coordinates, `located` flag |
| `GET /clusters` (Map tab) | groups complaints by cluster, sorted by urgency then size; front end merges clusters into **one bubble per locality** (size = complaints, colour = most urgent), rich popup per place; unlocated items listed, not plotted |
| `GET /results` (Model Results tab) | real-post results first, then synthetic tables |
| Safety | all user text HTML-escaped in the browser |

### 5.3 Batch prediction (judges' hidden test) — `predict.py`
| Step | What happens |
|---|---|
| 1 | Read CSV/TSV (UTF-8, UTF-8-BOM, cp1252); auto-detect text column (`text_raw`, `text`, `tweet`, `complaint`…) and id column; override with `--text-col/--id-col` |
| 2 | Each row through `triage()` inside its own error handler → any failure becomes `Other / Low` (no crash, no dropped row) |
| 3 | `rejected` (gibberish) → `Other / Low`; invalid labels → fallback |
| 4 | Duplicate clustering (falls back to one cluster per row on error) |
| 5 | **Safety net:** *live wire, open manhole, fire, electrocution* (whole words, also *livewire*) → urgency **High** |
| 6 | **Label mapping** from `config/labels.json` (judges' department / urgency names, column order, renames) |
| 7 | Write `post_id, department, urgency, location, issue_type, cluster_id` (or the configured columns) |

### 5.4 Reproducibility
`python -m src.setup_models` (run automatically by `start_project.bat`) builds, in order: CoLI LID model → transformer
LID head → transformer NER head → both classifiers (`train_aug.csv`) → discussion filter (or uses the shipped copy).
Library versions and the MiniLM revision are pinned; a fresh clone reproduces the predictions byte for byte.

---

## Appendix A — How every kind of input is handled

| Input type | Example | Path through the system | Result |
|---|---|---|---|
| English complaint | "Power cut since last night in Bellandur" | normalise → classify → evidence rules (Medium kept) | Electricity / Medium |
| Romanised Kannada | "nam area alli 2 dina inda neeru illa HSR Layout" | slang lexicon tags kn, gloss *water / no / since* → classify | Water supply / Medium, HSR Layout |
| Kannada script | "೩ ದಿನದಿಂದ ನೀರಿಲ್ಲ" | transliterated → `3 dinadinda neerilla` → classify; relevance via ನೀರ stem | Water supply / Medium (review flag: short post) |
| Kannada digits | "ಕರೆಂಟ್ ಇಲ್ಲ ೨ ದಿನದಿಂದ" | ೨ → 2, *dina* → duration evidence | Electricity / Medium (review flag: short post) |
| Life-safety | "live wire road mele bidde ide near Koramangala school" | safety evidence keeps High; relevance & validity always pass; predict.py safety net | Electricity / High |
| Civic opinion / petition | "pothole fixing is an urban MGNREGA, sign this petition" | civic word → relevant; no report evidence → discussion filter | Other / Low |
| Off-topic | "2 tiny kittens need a home!" | no civic term → relevance | Other / Low (needs_review) |
| Gibberish | "jj", "🙏🙏", "????" | validity `rejected` | Other / Low |
| Empty / blank row | "" | validity rejected; predict.py keeps the row | Other / Low |
| Personal data | "@BBMPCOMM call 9876543210" | privacy scrub before anything else | `<USER>`, `<PHONE>` |
| Unknown place | "near Hosa Road pothole" | gazetteer miss → regex fallback `near X` | location = Hosa Road (not on map) |
| Two issues | "drain overflow causing traffic jam at Silk Board" | model only — the guide's "root cause wins" rule is **not** enforced in code | Traffic / Medium (gold would be Drainage — known limitation) |
| Duplicate reports | two "gutter cover loose ide Silk Board alli" posts | same dept + location + issue, high similarity | same `cluster_id` |
| Judges use other labels | e.g. "BBMP-Roads" | `config/labels.json` mapping | renamed in the output CSV |

## Appendix B — Files by workstream

| Workstream | Main files |
|---|---|
| WS1 Data | `src/data_gen.py`, `src/data_prep.py`, `src/privacy.py`, `src/merge_augment.py`, `src/fetch_comments.py`, `src/build_label_sheet.py`, `src/build_real_sets.py`, `src/label_tools.py`, `src/check_real.py`, `src/build_civic_lexicon.py`, `data/` |
| WS2 Normalisation | `src/normalise/classical.py`, `src/normalise/transformer.py`, `src/normalise/kannada_translit.py`, `src/normalise/eval_norm.py`, `src/eval_coli.py` |
| WS3 Extraction | `src/extract/classical.py`, `src/extract/transformer.py`, `src/extract/eval_extract.py`, `data/gazetteer.csv` |
| WS4 Classification | `src/classify/classical.py`, `transformer.py`, `finetune.py`, `urgency_rules.py`, `discussion_filter.py`, `prior_shift.py`, `src/relevance.py`, `src/validity.py`, `src/eval_real.py`, `src/eval_ablation.py`, `src/eval_relevance.py`, `src/eval_shift.py`, `src/eval_validity.py` |
| WS5 Dedupe & dashboard | `src/dedupe/*.py`, `app/api.py`, `app/static/*`, `predict.py`, `config/labels.json`, `start_project.bat`, `src/setup_models.py` |
| Orchestration | `src/pipeline.py`, `src/config.py`, `eval/evaluate.py` |
