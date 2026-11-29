"""Shared configuration, labels, paths, and random seed utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED: int = 42

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SPLITS_DIR: Path = DATA_DIR / "splits"
EVAL_DIR: Path = ROOT_DIR / "eval"
FIGURES_DIR: Path = EVAL_DIR / "figures"
MODELS_DIR: Path = ROOT_DIR / "models"

DEPARTMENTS: list[str] = [
    "Roads",
    "Water supply",
    "Drainage",
    "Electricity and streetlights",
    "Garbage and sanitation",
    "Traffic",
    "Parks",
    "Other",
]

URGENCY_LEVELS: list[str] = ["High", "Medium", "Low"]


def set_seed(seed: int = SEED) -> None:
    """Fix Python, NumPy, and (if available) PyTorch random seeds."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except (ImportError, OSError):
        pass


def default_train_file() -> Path:
    """Training file used by every training entry point (one rule, so nothing silently overwrites models):
    data/real/train_real.csv (synthetic + real silver posts; git-ignored, built by src/train_real.py)
    if present, else data/splits/train_aug.csv, else data/splits/train.csv."""
    for path in (DATA_DIR / "real" / "train_real.csv", SPLITS_DIR / "train_aug.csv", SPLITS_DIR / "train.csv"):
        if path.exists():
            return path
    return SPLITS_DIR / "train.csv"
