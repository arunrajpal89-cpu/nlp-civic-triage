"""Extract a Kannada civic lexicon (Kannada script + Romanised spellings) from the Alar dictionary.

    python -m src.build_civic_lexicon "<path to alar.yml>"

Alar (V. Krishna, https://alar.ink, data: github.com/alar-dict/data) is licensed ODC-ODbL. The derived
lexicon written here (data/lexicon/civic_kannada.csv) is therefore also ODbL - see data/lexicon/NOTICE.md.

Selection: an entry is kept when one of its definitions' first clause is short (<= 6 words) and contains a
civic concept word (road, pit, water, drain, garbage, electricity, lamp, wire, flood, tree, traffic, ...).
Romanised forms: generated from Alar's phonetic notation (nīru -> niru / neeru), then any form that is an
English word (tagged `en` in the human-labelled CoLI-Kanglish data, or in our English vocabulary) is dropped,
so e.g. "male" (Kannada: rain) cannot fire on the English word "male".
"""

from __future__ import annotations

import argparse
import csv
import itertools
import re
import unicodedata
from collections import Counter
from pathlib import Path

import yaml

from src.config import DATA_DIR
from src.io_utils import write_csv_rows
from src.normalise.classical import ENGLISH_VOCAB

CONCEPTS = {
    "road": "Roads", "street": "Roads", "lane": "Roads", "pothole": "Roads", "pit": "Roads", "ditch": "Roads",
    "footpath": "Roads", "pavement": "Roads", "bridge": "Roads",
    "water": "Water supply", "tap": "Water supply", "pipe": "Water supply", "tank": "Water supply", "well": "Water supply",
    "drain": "Drainage", "gutter": "Drainage", "sewage": "Drainage", "sewer": "Drainage", "canal": "Drainage",
    "manhole": "Drainage", "flood": "Drainage", "mud": "Drainage",
    "garbage": "Garbage and sanitation", "rubbish": "Garbage and sanitation", "refuse": "Garbage and sanitation",
    "waste": "Garbage and sanitation", "filth": "Garbage and sanitation", "dirt": "Garbage and sanitation",
    "stench": "Garbage and sanitation", "dustbin": "Garbage and sanitation", "dust": "Garbage and sanitation",
    "electricity": "Electricity and streetlights", "current": "Electricity and streetlights",
    "lamp": "Electricity and streetlights", "light": "Electricity and streetlights",
    "wire": "Electricity and streetlights", "pole": "Electricity and streetlights",
    "traffic": "Traffic", "signal": "Traffic", "vehicle": "Traffic",
    "tree": "Parks", "branch": "Parks", "garden": "Parks", "park": "Parks",
    "mosquito": "Other", "dog": "Other",
}
CONCEPT_RE = re.compile(r"\b(" + "|".join(CONCEPTS) + r")s?\b", re.IGNORECASE)
KANNADA = re.compile(r"[ಀ-೿]")
# phonetic letter -> Romanised alternatives people actually type
MAP = {"c": ["ch", "c"], "ā": ["a", "aa"], "ī": ["i", "ee"], "ū": ["u", "oo"], "ē": ["e", "ee"], "ō": ["o", "oo"],
       "ṭ": ["t"], "ḍ": ["d"], "ṇ": ["n"], "ḷ": ["l"], "ś": ["sh", "s"], "ṣ": ["sh", "s"], "ŋ": ["n", "ng"],
       "ñ": ["n"], "ṛ": ["ru"], "ṃ": ["m"], "ḥ": [""], "ai": ["ai"], "au": ["au"]}


def romanise(phone: str, limit: int = 6) -> list[str]:
    word = phone.split()[0].strip(" -,.;()").lower() if phone.strip() else ""
    if not word or KANNADA.search(word):
        return []
    options = []
    for ch in word:
        if ch in MAP:
            options.append(MAP[ch])
        else:
            base = unicodedata.normalize("NFKD", ch)[0]
            options.append([base] if base.isalpha() else [""])
    out = []
    for combo in itertools.islice(itertools.product(*options), 64):
        w = "".join(combo)
        if w.isalpha() and w not in out:
            out.append(w)
        if len(out) >= limit:
            break
    return out


def english_words() -> set[str]:
    words = set(ENGLISH_VOCAB)
    for name in ("Train_Kanglish.csv", "Test_withLabels_Kanglish.csv"):
        p = DATA_DIR / "coli_kanglish" / name
        if p.exists():
            tags: dict[str, Counter] = {}
            with open(p, encoding="utf-8", errors="replace") as f:
                for r in csv.DictReader(f):
                    tags.setdefault(r["word"].lower(), Counter())[r["tag"]] += 1
            words |= {w for w, c in tags.items() if c.most_common(1)[0][0] == "en"}
    return words


# Curated civic seed words (Kannada script -> concept, department hint). Alar is used to VERIFY each word
# and to generate Romanised spellings from its phonetic field; automatic definition matching was too noisy
# (Alar definitions are descriptive: ರಸ್ತೆ = "a way made for traveling...", ಮರ = "a plant having a woody stem").
SEEDS = {
    "ರಸ್ತೆ": ("road", "Roads"), "ಬೀದಿ": ("street", "Roads"), "ದಾರಿ": ("road", "Roads"), "ಗುಂಡಿ": ("pit", "Roads"),
    "ಹಳ್ಳ": ("pit", "Roads"), "ಸೇತುವೆ": ("bridge", "Roads"), "ಕಾಲುದಾರಿ": ("footpath", "Roads"), "ಡಾಂಬರು": ("tar", "Roads"),
    "ನೀರು": ("water", "Water supply"), "ನಲ್ಲಿ": ("tap", "Water supply"), "ಕೊಳವೆ": ("pipe", "Water supply"),
    "ತೊಟ್ಟಿ": ("tank", "Water supply"), "ಕುಡಿಯುವ": ("drinking", "Water supply"),
    "ಚರಂಡಿ": ("drain", "Drainage"), "ಮೋರಿ": ("drain", "Drainage"), "ಕೊಳಚೆ": ("sewage", "Drainage"),
    "ಪ್ರವಾಹ": ("flood", "Drainage"), "ಕೆಸರು": ("mud", "Drainage"), "ಮಳೆ": ("rain", "Drainage"),
    "ಕಸ": ("garbage", "Garbage and sanitation"), "ಕೊಳಕು": ("dirt", "Garbage and sanitation"),
    "ಗಬ್ಬು": ("stench", "Garbage and sanitation"), "ದುರ್ವಾಸನೆ": ("stench", "Garbage and sanitation"),
    "ತಿಪ್ಪೆ": ("dump", "Garbage and sanitation"), "ಧೂಳು": ("dust", "Garbage and sanitation"),
    "ವಿದ್ಯುತ್ತು": ("electricity", "Electricity and streetlights"), "ದೀಪ": ("lamp", "Electricity and streetlights"),
    "ತಂತಿ": ("wire", "Electricity and streetlights"), "ಕಂಬ": ("pole", "Electricity and streetlights"),
    "ಮರ": ("tree", "Parks"), "ಕೊಂಬೆ": ("branch", "Parks"), "ಉದ್ಯಾನ": ("park", "Parks"),
    "ಸಂಚಾರ": ("traffic", "Traffic"), "ವಾಹನ": ("vehicle", "Traffic"), "ಅಪಘಾತ": ("accident", "Traffic"),
    "ಸೊಳ್ಳೆ": ("mosquito", "Other"), "ನಾಯಿ": ("dog", "Other"), "ಅಪಾಯ": ("danger", "Other"),
}
# Loanwords and colloquial spellings not headwords in Alar (Romanised forms written by hand)
EXTRA = {
    "ಕರೆಂಟ್": ("electricity", "Electricity and streetlights", "current|karent"),
    "ಟ್ರಾಫಿಕ್": ("traffic", "Traffic", "traffic|trafic"),
    "ಸಿಗ್ನಲ್": ("signal", "Traffic", "signal|signel"),
    "ಪಾರ್ಕ್": ("park", "Parks", "park"),
    "ಫುಟ್‌ಪಾತ್": ("footpath", "Roads", "footpath|futpath"),
    "ಮ್ಯಾನ್‌ಹೋಲ್": ("manhole", "Drainage", "manhole"),
}


def main(alar_path: str) -> None:
    with open(alar_path, encoding="utf-8") as f:
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        entries = yaml.load(f, Loader=loader)
    english = english_words()
    phones: dict[str, list[str]] = {}
    for e in entries:
        w = str(e.get("entry") or "").strip()
        if w in SEEDS and e.get("phone"):
            phones.setdefault(w, []).append(str(e["phone"]))
    rows, missing = [], []
    for word, (concept, dept) in SEEDS.items():
        if word not in phones:
            missing.append(word)
            continue
        roman: list[str] = []
        for ph in phones[word]:
            roman += [r for r in romanise(ph) if r not in roman]
        roman = [r for r in roman if len(r) >= 3 and r not in english]
        rows.append({"kannada": word, "romanised": "|".join(roman), "concept": concept,
                     "department_hint": dept, "alar_id": "verified"})
    for word, (concept, dept, roman) in EXTRA.items():
        rows.append({"kannada": word, "romanised": roman, "concept": concept, "department_hint": dept,
                     "alar_id": "manual"})
    entries = entries  # keep for the summary line
    if missing:
        print("Seed words not found as Alar headwords (skipped):", " ".join(missing))
    out_dir = DATA_DIR / "lexicon"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(out_dir / "civic_kannada.csv", rows, ["kannada", "romanised", "concept", "department_hint", "alar_id"])
    (out_dir / "NOTICE.md").write_text(
        "# civic_kannada.csv\n\nDerived from **Alar** Kannada-English dictionary by V. Krishna "
        "(https://alar.ink, https://github.com/alar-dict/data), licensed under the Open Database License "
        "(ODC-ODbL 1.0). This derived lexicon is shared under the same licence: "
        "https://opendatacommons.org/licenses/odbl/1-0/\n\nBuilt by `python -m src.build_civic_lexicon alar.yml`.\n",
        encoding="utf-8")
    print(f"Alar entries: {len(entries)} | civic Kannada words: {len(rows)} "
          f"({sum(r['alar_id'] == 'verified' for r in rows)} verified in Alar, "
          f"{sum(r['alar_id'] == 'manual' for r in rows)} manual loanwords)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("alar")
    main(ap.parse_args().alar)
