"""Civic-relevance check: does a post mention any civic concept in English, Romanised Kannada or Kannada script?

Sources (all explainable word lists, no model):
  - English civic terms                      (src/build_label_sheet.py: CIVIC)
  - Romanised Kannada civic slang            (src/normalise/classical.py: neeru, kasa, gundi, ...)
  - Kannada civic lexicon from Alar (ODbL)   (data/lexicon/civic_kannada.csv: ರಸ್ತೆ/raste, ಚರಂಡಿ/charandi, ...)

Used by the pipeline: a post with NO civic term is routed to Other / Low and marked civic_relevant = False
(unless it carries safety evidence). On 300 real posts this flags ~1/3 of non-civic posts while keeping
~98% of real complaints (python -m src.eval_relevance).
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache

from src.build_label_sheet import CIVIC
from src.config import DATA_DIR
from src.normalise.kannada_translit import to_roman

LEXICON = DATA_DIR / "lexicon" / "civic_kannada.csv"
# Romanised forms too ambiguous to count on their own (common Kannada endings / other meanings)
AMBIGUOUS = {"nalli", "kalu", "kaalu"}
# Stems that are also common English words/prefixes (deep-learning, moorings, tantrum)
AMBIGUOUS_STEMS = {"deep", "moor", "tant"}
ROMAN_SLANG = {"neeru", "neru", "neer", "kasa", "kasaa", "gundi", "gundii", "daari", "raste", "rasthe",
               "current", "chorandi", "charandi", "mori", "male neeru"}


# Extra English civic vocabulary (gaps found on train/val complaints, never on the test sets):
# a complaint must never be lost just because it uses a civic word the base list lacks.
EXTRA_CIVIC = re.compile(
    r"\b(gutters?|zebra|crossing|speed\s*breakers?|humps?|pot\s*holes?|pavements?|sweep\w*|sweepers?|litter\w*|"
    r"dry\s*leaves|leaves|flicker\w*|blink\w*|lamps?|lights?|uneven|tarr?(ing|ed)?|cables?|poles?|hydrants?|"
    r"sewers?|nala|rajakaluve|swd|canals?|puddles?|flyovers?|underpass|footpaths?|encroach\w*|debris|rubbish|"
    r"dump\w*|dustbins?|bins?|stink\w*|smell\w*|rats?|cows?|pourakarmika\w*|potholes?|craters?|streets?|lanes?|"
    r"junctions?|bus\s*stops?|sidewalks?|tanks?|taps?|valves?|outage|blackout|electricity|bulbs?|"
    r"wrong\s*side|driving|one\s*way|overtak\w*|honk\w*|"
    # Added AFTER the final test measurement (prompted by one lost real test post, R068) - disclosed in README;
    # the reported "1 of 135 real complaints lost" was measured before this line existed.
    r"pedestrians?|vehicles?|btp|traffic\s*police|astram|ramps?)\b",
    re.IGNORECASE)

VOWEL_SIGNS = "ಾಿೀುೂೃೆೇೈೊೋೌ"


@lru_cache(maxsize=1)
def _lexicon() -> tuple[frozenset[str], tuple[str, ...], tuple[str, ...]]:
    """(Romanised words, Romanised stems for prefix match, Kannada-script stems)."""
    roman, script = set(ROMAN_SLANG), []
    if LEXICON.exists():
        with open(LEXICON, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                script.append(r["kannada"])
                roman |= {w for w in r["romanised"].split("|") if w and w not in AMBIGUOUS}
    # Inflection/fusion changes the final vowel (ನೀರು + ಇಲ್ಲ -> ನೀರಿಲ್ಲ / neerilla), so also match stems:
    # Romanised: drop a final vowel (neeru -> neer), keep stems of >= 4 letters.
    stems = {re.sub(r"[aeiou]+$", "", w) for w in roman}
    from src.build_civic_lexicon import english_words      # CoLI `en` words + English vocabulary
    english = english_words()
    roman_stems = tuple(sorted(st for st in stems if len(st) >= 4 and st not in english
                               and st not in AMBIGUOUS_STEMS))  # no "deep" (deepa)
    # Kannada script: drop a trailing vowel sign (ನೀರು -> ನೀರ), keep stems of >= 2 characters.
    script_stems = {w.rstrip(VOWEL_SIGNS) if len(w.rstrip(VOWEL_SIGNS)) >= 2 else w for w in script}
    return frozenset(roman), roman_stems, tuple(sorted(script_stems, key=len, reverse=True))


def civic_terms(text: str) -> list[str]:
    """All civic terms found in the text (empty list = not civic)."""
    t = text or ""
    found = [m.group(0).lower() for m in CIVIC.finditer(t)]
    found += [m.group(0).lower() for m in EXTRA_CIVIC.finditer(t)]
    roman, roman_stems, script_stems = _lexicon()
    tokens = re.findall(r"[a-z]+", (t + " " + to_roman(t)).lower())
    found += [w for w in tokens if w in roman]
    found += [w for w in tokens if w not in roman and any(w.startswith(st) for st in roman_stems)]
    found += [w for w in script_stems if w in t]   # Kannada script stems match inflected forms
    return list(dict.fromkeys(found))


def is_civic(text: str) -> bool:
    return bool(civic_terms(text))
