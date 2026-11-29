"""WS1 data preparation entrypoint."""

from __future__ import annotations

from src.benchmarks import load_lince_sample
from src.config import (
    DATA_DIR,
    EVAL_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    SPLITS_DIR,
    set_seed,
)
from src.data_gen import generate_dataset


def ensure_dirs() -> None:
    """Create standard project data and output directories."""
    for d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, SPLITS_DIR, EVAL_DIR, FIGURES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def main() -> None:
    set_seed()
    ensure_dirs()
    summary = generate_dataset(n_total=1000)
    lince = load_lince_sample(max_rows=200)
    print(f"Generated {summary['n_total']} posts (synthetic_share={summary['synthetic_share']:.0%}).")
    print(f"Splits: {summary['splits']}")
    print(
        f"Cohen's kappa (200-post simulated placeholder): "
        f"department={summary['cohen_kappa_department']:.4f}, "
        f"urgency={summary['cohen_kappa_urgency']:.4f}"
    )
    print(f"LinCE benchmark sample loaded: {len(lince)} rows.")


if __name__ == "__main__":
    main()
