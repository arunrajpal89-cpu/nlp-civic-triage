"""LinCE and GLUECoS benchmark loader for language ID & normalisation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import RAW_DIR


def load_lince_sample(max_rows: int = 200) -> list[dict[str, Any]]:
    """Attempt to load a LinCE language-ID subset via Hugging Face datasets.

    Returns a list of {tokens, tags, source='benchmark', dataset='lince'}.
    Falls back to a small documented placeholder note if offline/blocked.
    """
    cache_path = RAW_DIR / "lince_sample.json"
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("lince", "lid_hineng", split="validation", trust_remote_code=True)
        rows = []
        for i, item in enumerate(ds):
            if i >= max_rows:
                break
            rows.append(
                {
                    "tokens": item.get("words", []),
                    "tags": item.get("lid", []),
                    "source": "benchmark",
                    "dataset": "lince_lid_hineng",
                }
            )
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        return rows
    except Exception as exc:
        status_path = RAW_DIR / "benchmarks_status.txt"
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        status_path.write_text(
            f"LinCE/GLUECoS download skipped or unavailable ({type(exc).__name__}: {exc}).\n"
            "Loader is implemented in src/benchmarks.py; run with `datasets` installed and network access.\n",
            encoding="utf-8",
        )
        return []


def load_gluecos_info() -> dict[str, str]:
    """Return GLUECoS benchmark metadata and local availability status."""
    return {
        "name": "GLUECoS",
        "tasks": "LID, POS, NER, Sentiment, NLI, QA (code-mixed EN-HI / EN-ES)",
        "loader": "src/benchmarks.py::load_lince_sample",
        "note": "Used as external code-mixed LID benchmark reference alongside Kannada-English posts.",
    }
