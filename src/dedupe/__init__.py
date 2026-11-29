"""Duplicate complaint clustering module."""

# Similarity thresholds tuned on train.csv by `python -m src.dedupe.eval_dedupe`.
# Update these if you re-run the evaluation and the tuned values change.
TUNED_THRESHOLDS = {"classical": 0.30, "transformer": 0.45}
