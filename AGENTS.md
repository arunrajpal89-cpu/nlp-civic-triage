# AGENTS.md — PS2 Code-Mixed Civic Complaint Triage

## 1. Project Summary
PS2: Code-Mixed Civic Complaint Triage (Kannada-English, Roman script).
Citizens post civic complaints like `"Silk Board hatra pothole 3 days aaytu"`.
This system scrubs PII, normalises code-mixed text (language ID, transliteration, spelling cleanup), extracts location/landmark/issue_type, classifies department and urgency, groups near-duplicate complaints via cosine similarity, and serves a FastAPI + Leaflet dashboard.

## 2. Repo Layout
- `data/` — Raw, processed, splits (`train.csv`, `val.csv`, `test.csv`), `gazetteer.csv`, `annotation_guide.md`.
- `src/` — Core modules: `privacy.py`, `pipeline.py`, `normalise/`, `extract/`, `classify/`, `dedupe/` (each with `classical.py` and `transformer.py`).
- `eval/` — Evaluation scripts (`evaluate.py`), `results.csv`, and `figures/` (confusion matrices).
- `app/` — FastAPI backend (`api.py`) and plain HTML/CSS/JS + Leaflet frontend (`static/`).
- `notebooks/` — Colab fine-tuning notebook (`colab_finetune.ipynb`).
- `tests/` — Unit and integration tests (`pytest`).
- Root files: `predict.py`, `requirements.txt`, `README.md`, `Makefile`, `AGENTS.md`.

## 3. Exact Commands
- Setup: `pip install -r requirements.txt`
- Make targets: `make data`, `make normalise`, `make extract`, `make classify`, `make dedupe`, `make eval`, `make app`, `make predict`
  *(On Windows without `make`, run the underlying `python -m ...` commands listed in `Makefile`.)*
- Run tests: `pytest -q`
- Start dashboard: `uvicorn app.api:app --host 127.0.0.1 --port 8000`
- Run batch prediction: `python predict.py --input data/splits/test.csv --output predictions.csv --track classical`

## 4. Conventions
- Python 3.10+, fixed random seed `42` everywhere (`random`, `numpy`, `torch`, `sklearn`).
- Type hints on all public functions; small, single-purpose, well-commented functions.
- Every core module exposes the same signature in both `classical.py` and `transformer.py`:
  - `normalise(text: str) -> dict` (`{"text_clean": str, "lang_tags": list[tuple[str, str]]}`)
  - `extract(text: str) -> dict` (`{"location": str, "landmark": str, "issue_type": str}`)
  - `classify(text: str) -> dict` (`{"department": str, "urgency": str}`)
  - `dedupe(records: list[dict], threshold: float = 0.6) -> list[int]`
- Fine-tuning scripts must support `--small` (subset of data, 1 epoch on CPU) and full T4 Colab runs.

## 5. Hard Rules
- Compare a classical method (Modules 1-4) and a transformer method (Module 5) for every core task; report metrics for both.
- Open-source libraries and models only (NLTK, spaCy, scikit-learn, Hugging Face, sentence-transformers).
- Run `src/privacy.py` on all data to scrub `@handles`, phones, and emails (`<USER>`, `<PHONE>`, `<EMAIL>`).
- Never train or tune on `data/splits/test.csv`.
- Never invent metrics: every number in `README.md` and `eval/results.csv` must come from a script in this repo.
- Synthetic data must be labelled `source=synthetic`, and its share disclosed.

## 6. Labels
- **Departments (8):** `Roads`, `Water supply`, `Drainage`, `Electricity and streetlights`, `Garbage and sanitation`, `Traffic`, `Parks`, `Other`.
- **Urgency (3):**
  - `High`: safety risk (open manhole, live wire, flooding) or many people affected.
  - `Medium`: service disruption lasting more than 2 days.
  - `Low`: nuisance or cosmetic issues.

## 7. Workstream Checklist
- [x] WS0: Setup (`AGENTS.md`, layout, `requirements.txt`, seed 42, `Makefile`)
- [x] WS1: Data (~1,000 posts, BIO tags, `annotation_guide.md`, kappa, privacy scrub, LinCE/GLUECoS loader, 70/15/15 splits)
- [x] WS2: Normalisation (classical + transformer `normalise()`, language ID accuracy)
- [x] WS3: Extraction (gazetteer/regex/spaCy + token classifier `extract()`, span F1)
- [x] WS4: Classification (TF-IDF + IndicBERT/mBERT `classify()`, accuracy, macro-F1, confusion matrices, failure examples)
- [x] WS5: Duplicates & Dashboard (`dedupe()`, FastAPI + Leaflet 3-view dashboard)
- [x] WS6: Wrap-up (`predict.py`, `README.md`, Q&A cheat sheet, fresh-clone check)
- [x] Final: Unslop Dashboard (`app/static/` audit + passes, no API contract changes)

## 8. Do-Not List
- Do NOT create `CLAUDE.md`, `.claude/`, `.cursorrules`, or `GEMINI.md`.
- Do NOT commit model checkpoints or raw downloaded datasets (`.gitignore` them).
  - Documented exception: `data/shipped_models/discussion_filter.pkl` (650 KB) is committed because its training
    posts are private (`data/real/`), so clones could not rebuild it; shipping it keeps outputs identical.
- Do NOT change API contracts during the unslop design pass.
