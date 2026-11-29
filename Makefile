PYTHON ?= python

.PHONY: data normalise extract classify dedupe eval app predict test

data:
	$(PYTHON) -m src.data_prep

normalise:
	$(PYTHON) -m src.normalise.eval_norm

extract:
	$(PYTHON) -m src.extract.eval_extract

classify:
	$(PYTHON) -m src.classify.train_eval

dedupe:
	$(PYTHON) -m src.dedupe.eval_dedupe

eval:
	$(PYTHON) -m eval.evaluate

app:
	$(PYTHON) -m uvicorn app.api:app --host 127.0.0.1 --port 8000

predict:
	$(PYTHON) predict.py --input data/splits/test.csv --output predictions.csv --track classical

test:
	$(PYTHON) -m pytest -q
