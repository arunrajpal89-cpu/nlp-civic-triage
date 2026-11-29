# Code-Mixed Civic Complaint Triage for Bengaluru (PS2)

**Course:** Natural Language Processing (24CSE154) · **Problem statement:** PS2 · **Language pair:** Kannada–English (Roman + Kannada script)

## 1. Problem and approach
Citizens post civic complaints in mixed Kannada–English ("Silk Board hatra huge pothole, 3 days aaytu") and city staff sort them by hand.
We built a pipeline that, for every post, **(1)** removes personal data, **(2)** normalises the code-mixed text (word-level language ID,
spelling repair, Roman→Kannada transliteration), **(3)** extracts location, landmark and issue type, **(4)** routes it to one of 8 departments
and an urgency level (High/Medium/Low), **(5)** flags non-complaints, and **(6)** groups duplicate reports. A FastAPI + Leaflet dashboard
shows live triage, a map of predicted clusters and the evaluation tables. Every workstream compares a classical method (Modules 1–4)
with a transformer method (Module 5) on identical splits (seed 42).

| Workstream | Classical | Transformer |
|---|---|---|
| Normalisation | Kannada lexicon + char-trigram LID, edit-distance spelling | MiniLM token embeddings + LR head |
| Extraction | Gazetteer (44 places) + issue phrase rules | MiniLM token embeddings + BIO head |
| Classification | Word + char (2–5) TF-IDF → Logistic Regression | MiniLM sentence embeddings + head; mBERT fine-tuned end-to-end |
| Duplicates | TF-IDF cosine + constraints | Centred MiniLM cosine + constraints |

**Data.** 1,000 template posts (train 700 / val 150 / test 150) plus 300 varied LLM-written posts (6 style batches: short rants, long
posts, Kannada script, typos/emoji, multi-issue/sarcasm, non-complaints) merged into a 1,000-row training set with a leak guard. For an honest
real-world estimate we collected **160 short real posts** from r/bangalore and r/Bengaluru (public archive, 2023+, PII scrubbed).
All synthetic data is marked as such.

**Engineering for the hidden test.** `predict.py` auto-detects input columns, never crashes on a bad row, and applies a safety net that forces
`High` urgency for *live wire / open manhole / fire / electrocution*. A three-layer **validity gate** (text check → known-vocabulary check →
classifier confidence ≥ 0.40 for short posts) rejects gibberish such as "jj". Labels map to the judges' format via `config/labels.json`.

## 2. Classical vs transformer results

| Task (test set) | Metric | Classical | Transformer |
|---|---|:---:|:---:|
| LID (100 posts, 1,121 tokens) | Word accuracy | **0.905** | 0.645 |
| Extraction (BIO spans) | F1 | **0.710** | 0.131 |
| Department (template test) | Macro-F1 | **1.000** | 0.947 |
| Urgency (template test) | Macro-F1 | **0.987** | 0.967 |
| Duplicates (300 posts, 27 gold pairs) | Pairwise F1 | **0.667** | 0.583 |
| **Department (160 real posts)** | Accuracy | **0.663** | 0.619 (mBERT 0.531) |
| **Department (88 real civic posts)** | Accuracy | **0.739** | 0.727 |
| **Urgency (160 real posts)** | Accuracy | 0.631 | **0.650** (mBERT 0.506) |
| Validity gate | Non-complaints caught / real complaints wrongly flagged | 100% / 0% | — |

*Real-post gold labels are LLM labels pending human verification. mBERT = end-to-end fine-tuned multilingual BERT.*

**Key findings.**
1. **Template scores are misleading.** Every template test post is ≥80% similar to a training template. Trained on templates only,
   accuracy on 300 varied posts drops from 1.00 to **0.77** (department) and **0.65** (urgency); the MiniLM track's urgency falls to **0.52**.
2. **Real data is different.** Real complaints are mostly English (13/160 code-mixed), 45% of posts are not complaints, and true urgency is
   mostly Low. Trained on balanced data, both tracks predicted `High` ~4× too often (urgency accuracy 0.41 / 0.43).
3. **Evidence rules fix urgency.** Keeping a predicted urgency only when the text contains guide-defined evidence (safety risk for High,
   multi-day disruption for Medium) raises real urgency accuracy to **0.63 / 0.65** while template accuracy stays 0.99 / 0.97. An EM
   label-shift correction for departments was tested and **dropped**: it collapsed towards "Other" (real accuracy 0.66 → 0.49).
4. **Bigger is not better with little real data.** Fine-tuned mBERT scores 1.00 on templates but only 0.53 (department) on real posts;
   TF-IDF + logistic regression generalises best.
5. **Duplicates** improved from F1 0.23 / 0.001 to **0.67 / 0.58** by enforcing same-department / same-location constraints, centring
   embeddings, and tuning thresholds on train with predicted (not gold) metadata.

## 3. Five failure examples (real posts, classical track, final system)

| # | Post (excerpt) | Gold | Predicted | Why it failed |
|---|---|---|---|---|
| 1 | "#Mosquito bat Repair in #kannada" | Other / Low | Drainage / Low | Non-complaint; "mosquito" is a drainage cue in training data |
| 2 | "…why are fixed charges so high for my BESCOM bill ~ ₹1160?" | Other / Low | Water supply / Low | Billing query, not a civic fault; vocabulary overlaps with utility complaints |
| 3 | "Sewage pipeline clogged. Manhole sewage water overflowing" | Drainage / Medium | Water supply / Medium | "pipeline" is a strong Water-supply cue |
| 4 | "Tree fell on a BYD car … while waiting at the Wipro signal" | Parks / High | Traffic / High | Context word "signal" outweighs the root cause (tree) |
| 5 | "Pothole … caused a two-wheeler person to fall … chain accident" | Roads / High | Roads / Medium | Model said Medium; the rules only downgrade, never upgrade |

## 4. Limitations and next steps
Human labelling of the real set (tooling ready: `src/label_tools.py`) to replace LLM gold and compute real kappa; learning urgency from real
labelled posts instead of rules; a topical relevance classifier for off-topic posts; more real code-mixed data (comments, X, WhatsApp);
native-speaker review of LID gold (currently AI-assisted per-word-type review); a larger gazetteer (44 places today).
