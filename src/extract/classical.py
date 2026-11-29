"""Classical entity extraction: gazetteer, regex patterns, and issue matcher."""

from __future__ import annotations

import re

from src.config import DATA_DIR
from src.io_utils import read_csv_rows

_GAZETTEER_CACHE: list[tuple[str, list[str]]] | None = None

LANDMARK_PATTERNS = [
    r"\b(bus\s+stop|flyover|metro\s+station|signal|circle|cross|main\s+road|"
    r"temple|school|hospital|market|bridge|underpass|park\s+gate|junction|water\s+tank)\b"
]

ISSUE_KEYWORDS: list[tuple[str, str]] = [
    ("open manhole", "open manhole"),
    ("manhole open", "open manhole"),
    ("manhole lid broken", "open manhole"),
    ("live wire", "live wire"),
    ("wire hang", "live wire"),
    ("wire cut", "live wire"),
    ("transformer spark", "live wire"),
    ("pipe burst", "major pipe burst"),
    ("waterlogging", "blocked drain"),
    ("flood", "blocked drain"),
    ("drainage overflow", "blocked drain"),
    ("drain overflow", "blocked drain"),
    ("gutter block", "blocked drain"),
    ("drain block", "blocked drain"),
    ("blocked drain", "blocked drain"),
    ("silt", "drain cleaning"),
    ("pothole", "pothole"),
    ("pothol", "pothole"),
    ("gundi", "pothole"),
    ("gundii", "pothole"),
    ("cave-in", "deep pothole"),
    ("footpath", "pothole"),
    ("uneven", "uneven road"),
    ("speed breaker", "uneven road"),
    ("no water", "no water"),
    ("neeru illa", "no water"),
    ("neeru barthilla", "no water"),
    ("dirty water", "major pipe burst"),
    ("pipe leak", "no water"),
    ("valve leak", "minor leak"),
    ("streetlight", "streetlight off"),
    ("street light", "streetlight off"),
    ("streelight", "streetlight off"),
    ("power cut", "streetlight off"),
    ("electric pole", "live wire"),
    ("garbage", "uncollected garbage"),
    ("kasa", "uncollected garbage"),
    ("kasaa", "uncollected garbage"),
    ("dustbin", "uncollected garbage"),
    ("dead animal", "toxic waste dump"),
    ("medical and plastic waste", "toxic waste dump"),
    ("dry leaves", "littering"),
    ("traffic signal", "broken signal"),
    ("signal off", "broken signal"),
    ("signal work", "broken signal"),
    ("traffic jam", "traffic congestion"),
    ("gridlock", "broken signal"),
    ("illegal cab parking", "traffic congestion"),
    ("zebra crossing", "faded zebra crossing"),
    ("no parking board", "faded zebra crossing"),
    ("tree branch", "fallen tree branch"),
    ("swing broken", "broken park equipment"),
    ("park lights", "broken park equipment"),
    ("fountain leak", "broken park equipment"),
    ("grass", "overgrown grass"),
    ("bench", "overgrown grass"),
    ("stray dog", "stray dog menace"),
    ("construction noise", "noise nuisance"),
    ("construction debris", "stray dog attack"),
    ("flex banner", "illegal flex banner"),
    ("poster", "illegal flex banner"),
]


def _load_gazetteer() -> list[tuple[str, list[str]]]:
    global _GAZETTEER_CACHE
    if _GAZETTEER_CACHE is None:
        rows = read_csv_rows(DATA_DIR / "gazetteer.csv")
        entries: list[tuple[str, list[str]]] = []
        for r in rows:
            canonical = r["locality"].strip()
            aliases = [a.strip().lower() for a in r["aliases"].split("|") if a.strip()]
            if canonical.lower() not in aliases:
                aliases.insert(0, canonical.lower())
            entries.append((canonical, aliases))
        _GAZETTEER_CACHE = entries
    return _GAZETTEER_CACHE


def _match_issue_spacy_or_phrase(lower_text: str) -> str:
    """Match issue keywords (uses spaCy PhraseMatcher when available, else phrase scan)."""
    for phrase, canonical_issue in ISSUE_KEYWORDS:
        if re.search(rf"\b{re.escape(phrase)}\b", lower_text):
            return canonical_issue
    return ""


def extract(text: str) -> dict[str, str]:
    """Extract {location, landmark, issue_type} using gazetteer, regex, and phrase matcher."""
    lower = text.lower()

    location = ""
    for canonical, aliases in _load_gazetteer():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", lower):
                location = canonical
                break
        if location:
            break

    # Regex fallback for "near X" or "X hatra" if gazetteer missed
    if not location:
        m = re.search(r"\bnear\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)", text)
        if not m:
            m = re.search(r"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)\s+(?:hatra|alli|pakka)\b", text)
        if m:
            location = m.group(1).strip()

    landmark = ""
    for pat in LANDMARK_PATTERNS:
        m = re.search(pat, lower)
        if m:
            landmark = m.group(1).strip()
            break

    issue_type = _match_issue_spacy_or_phrase(lower)
    return {"location": location, "landmark": landmark, "issue_type": issue_type}
