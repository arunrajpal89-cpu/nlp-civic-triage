"""CSV I/O helpers that work with stdlib csv (and pandas if available)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into a list of dicts."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(
    path: str | Path,
    rows: Iterable[dict[str, object]],
    fieldnames: list[str],
) -> None:
    """Write a list of dicts to a UTF-8 CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
