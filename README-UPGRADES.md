# Civic Intelligence upgrades (overlay)

This overlay adds three features to the supplied `nlp-civic-triage` project:

1. **Evidence-based explanations**: `/triage` now returns an `explanation` object showing configured urgency phrase matches and extracted fields. It explicitly does not claim SHAP/LIME causal attribution. The classical department score is an uncalibrated model score, not a probability of correctness.
2. **Locality hotspot summaries**: new `GET /hotspots` aggregates complaints by gazetteer locality; the Map & Clusters view displays the top localities. These are counts in the existing held-out test sample, not live city statistics or population-normalised risk.
3. **Code-mixed robustness benchmark**: `scripts/robustness_benchmark.py` runs manually authored language/script variants through the pipeline and reports prediction consistency. Consistency is not accuracy.

## Install on Arch Linux
From the project root (`~/Projects/nlp-civic-triage`), extract this ZIP into the project and allow overwrite of the listed files. Or copy the overlay contents preserving directories.

```bash
# Back up files first
git status --short
cp app/api.py app/api.py.before-upgrades
cp app/static/app.js app/static/app.js.before-upgrades
cp app/static/styles.css app/static/styles.css.before-upgrades

# Extract overlay ZIP into project root
unzip -o ~/Downloads/civic-intelligence-upgrades.zip -d .

# Run tests and launch
source .venv/bin/activate
python -m pytest -q
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

If your ZIP is saved elsewhere, adjust the unzip path. Open `http://127.0.0.1:8000`.

## Run robustness benchmark
```bash
python scripts/robustness_benchmark.py --track classical
python scripts/robustness_benchmark.py --track transformer
```
It writes `eval/robustness_results.csv`. Review the individual rows; do not report consistency as accuracy.

## API checks
```bash
curl -s http://127.0.0.1:8000/hotspots | python -m json.tool
curl -s -X POST http://127.0.0.1:8000/triage \
  -H 'Content-Type: application/json' \
  -d '{"text":"4th A main road nalli yeradu light work agtilla, 3 days aaytu","track":"classical"}' | python -m json.tool
```

The benchmark and UI are additive. Existing model weights and datasets are not modified.
