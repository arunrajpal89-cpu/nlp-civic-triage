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
| LID, human-labelled CoLI-Kanglish (4,007 words) | Accuracy | **0.939** (was 0.601) | 0.451 |
| Extraction (BIO spans, synthetic) | F1 | **0.710** | 0.131 |
| Department / urgency (template test) | Macro-F1 | **1.000 / 0.987** | 0.966 / 0.960 |
| Duplicates (300 posts, 27 gold pairs) | Pairwise F1 | **0.667** | 0.583 |
| **Department (300 real posts, full pipeline)** | Accuracy | **0.690** | 0.667 (mBERT 0.53*) |
| **Urgency (300 real posts, full pipeline)** | Accuracy | 0.677 | **0.690** (mBERT 0.51*) |
| Real complaints wrongly removed by filters | Count | 1 of 135 | 1 of 135 |

*Real gold = LLM labels pending human verification. \*mBERT measured on the earlier 160-post real set.*

**Key findings.**
1. **Template scores are misleading:** trained on templates only, accuracy on 300 varied posts drops 1.00 → 0.77 (department),
   1.00 → 0.65 (urgency). We therefore built a 300-post real Reddit test set.
2. **Our own LID answer key flattered us:** on human-labelled CoLI-Kanglish words the original classical LID scored 0.60;
   a char n-gram model trained on CoLI train reaches **0.94** and is now shipped.
3. **Urgency evidence rules** (from the annotation guide) lift real urgency 0.46 → **0.65 / 0.67**; an EM label-shift
   correction for departments collapsed towards "Other" and was dropped.
4. **Separating complaints from chatter:** 55% of real posts are not complaints. A civic-relevance check (English +
   Romanised Kannada + a Kannada lexicon derived from the Alar dictionary) plus a conservative complaint-vs-discussion
   classifier lift real department accuracy **0.64 → 0.69** (classical) and **0.59 → 0.67** (transformer), removing
   0 complaints on synthetic sets and 1 of 135 on real posts.
5. **Kannada script was invisible** to the classical pipeline; a transliterator (೩ ದಿನದಿಂದ ನೀರಿಲ್ಲ → "3 dinadinda neerilla")
   now routes script posts correctly. **Bigger is not better:** fine-tuned mBERT is the weakest track on real posts.

## 3. Five failure examples (real posts, classical track, final pipeline)

| # | Post (excerpt) | Gold | Predicted | Why it failed |
|---|---|---|---|---|
| 1 | "Check out ರಸ್ತೆ ಗುಂಡಿ ಗಮನ (Fix Pothole) … an official app to report potholes" | Other / Low | Roads / Low | App announcement full of civic words; passes relevance and the cautious discussion filter |
| 2 | "…why are fixed charges so high for my BESCOM bill ~ ₹1160?" | Other / Low | Electricity / Low | Billing query, not a civic fault; agency name drives the department |
| 3 | "Garbage dumping right outside our apartment is out of control" | Garbage / Medium | Other / Low | The classifier itself misses a real complaint (short, no template-like phrasing) |
| 4 | "Tree fell on a BYD car … while waiting at the Wipro signal" | Parks / High | Traffic / High | Context word "signal" outweighs the root cause (tree) |
| 5 | "Pothole … caused a two-wheeler person to fall … chain accident" | Roads / High | Roads / Medium | Model said Medium; the urgency rules only downgrade, never upgrade |

## 4. Limitations and next steps
Human labels for the real set (tool ready) to replace LLM gold and compute kappa; learn urgency from real labelled posts;
better separation of civic opinions from complaints; more real code-mixed data (only 5 of ~4,900 scraped comments were
code-mixed); a larger gazetteer. Data: CoLI-Kanglish (MIT), Alar dictionary (ODbL), Reddit via Arctic Shift (private).
