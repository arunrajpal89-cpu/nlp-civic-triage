"""WS1 dataset generation, BIO tagging, agreement scoring, and stratified split.

Generates ~1,000 realistic Kannada-English (Roman script) civic complaints from
68 hand-crafted templates in 24 issue groups across all 8 departments and 3 urgency levels.
All generated posts are labelled source='synthetic' and scrubbed via src/privacy.py.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR,
    DEPARTMENTS,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    SPLITS_DIR,
    URGENCY_LEVELS,
    set_seed,
)
from src.io_utils import read_csv_rows, write_csv_rows
from src.privacy import scrub_pii

LANDMARKS = [
    "bus stop",
    "flyover",
    "metro station",
    "signal",
    "circle",
    "cross",
    "main road",
    "temple",
    "school",
    "hospital",
    "market",
    "bridge",
    "underpass",
    "park gate",
    "junction",
    "water tank",
]

# (department, urgency, issue_type, template_list)
# Templates use {loc}, {lm}, {dur}, {pii_prefix}
TEMPLATES: list[tuple[str, str, str, list[str]]] = [
    # Roads
    ("Roads", "High", "deep pothole", [
        "{loc} {lm} hatra huge pothole ide bikes biddhogthave bega fix maadi",
        "Tumba dangerous gundi near {loc} {lm} night alli kanalla",
        "Road cave-in aagide {loc} {lm} pakka accident aagbahudu urgent nodi",
        "{loc} main road alli big pothole full neeru tumbide heavy risk",
    ]),
    ("Roads", "Medium", "pothole", [
        "{loc} {lm} hatra pothole {dur} aaytu yaaru nodthilla",
        "{loc} alli road full gundi ide {dur} inda problem aagthide",
        "Footpath tiles murdu hogide {loc} {lm} near {dur} aaytu",
        "{loc} road tar ellavu hogide {dur} inda dust barthide",
    ]),
    ("Roads", "Low", "uneven road", [
        "{loc} {lm} hatra road swalpa uneven ide repair maadi",
        "Speed breaker paint hogide {loc} near nodi",
        "{loc} side road alli small pothole ide",
    ]),
    # Water supply
    ("Water supply", "High", "major pipe burst", [
        "{loc} {lm} hatra BWSSB main pipe burst aagi road full neeru",
        "Whole {loc} area alli {dur} inda neeru illa tumba kashta aagide",
        "{loc} alli sewage mix aagiro dirty water tap alli barthide urgent check maadi",
    ]),
    ("Water supply", "Medium", "no water", [
        "{loc} {lm} side alli {dur} inda neeru barthilla please help",
        "Water supply irregular ide {loc} alli {dur} aaytu",
        "{loc} alli tap water pressure tumba kammi ide {dur} inda",
        "Pipe leak aagthide {loc} {lm} hatra neeru waste aagthide {dur} aaytu",
    ]),
    ("Water supply", "Low", "minor leak", [
        "{loc} {lm} near small valve leak ide nodi",
        "Morning water timing late aagthide {loc} alli",
    ]),
    # Drainage
    ("Drainage", "High", "open manhole", [
        "{loc} {lm} hatra manhole open ide tumba danger makkalu biddhogbahudu",
        "Drainage overflow aagi {loc} road full flood aagide urgent nodi",
        "{loc} underpass alli storm water drain block aagi heavy waterlogging",
        "Manhole lid broken ide {loc} {lm} near immediate replace maadi",
    ]),
    ("Drainage", "Medium", "blocked drain", [
        "{loc} {lm} pakka gutter block aagi {dur} inda bad smell barthide",
        "Drainage neeru road mele barthide {loc} alli {dur} aaytu",
        "{loc} alli storm drain clean madilla {dur} inda mosquito jasti",
    ]),
    ("Drainage", "Low", "drain cleaning", [
        "{loc} {lm} side drain alli silt tumbide clean maadi",
        "Small gutter cover loose ide {loc} alli",
    ]),
    # Electricity and streetlights
    ("Electricity and streetlights", "High", "live wire", [
        "{loc} {lm} hatra live wire hang aagthide tumba danger bega banni",
        "Transformer spark aagthide {loc} near fire risk ide urgent",
        "Electric pole bend aagide {loc} {lm} pakka anytime biddhogbahudu",
        "{loc} alli current wire cut aagi road mele biddide",
    ]),
    ("Electricity and streetlights", "Medium", "streetlight off", [
        "{loc} {lm} hatra streetlights {dur} inda work aagthilla full dark",
        "No street light in {loc} road {dur} aaytu night alli bhaya aagutte",
        "{loc} alli frequent power cut aagthide {dur} inda",
    ]),
    ("Electricity and streetlights", "Low", "flickering streetlight", [
        "{loc} {lm} near one streetlight blink aagthide",
        "Junction box door open ide {loc} alli lock maadi",
    ]),
    # Garbage and sanitation
    ("Garbage and sanitation", "High", "toxic waste dump", [
        "{loc} {lm} hatra huge garbage pile road block aagide full stink",
        "Medical and plastic waste burn madthidare {loc} near smoke tumba ide",
        "Dead animal road mele ide {loc} {lm} hatra bega clear maadi",
    ]),
    ("Garbage and sanitation", "Medium", "uncollected garbage", [
        "{loc} {lm} pakka kasa {dur} inda collect madilla",
        "Garbage auto {dur} inda barthilla {loc} alli dustbin overflow",
        "{loc} alli kasa tumba haakidare {dur} aaytu yaaru clean madthilla",
    ]),
    ("Garbage and sanitation", "Low", "littering", [
        "{loc} {lm} near dry leaves sweep madbeku",
        "Extra dustbin beku {loc} {lm} hatra",
    ]),
    # Traffic
    ("Traffic", "High", "broken signal", [
        "{loc} {lm} traffic signal work aagthilla heavy jam accident risk",
        "Total gridlock at {loc} {lm} signal off ide police illa",
        "{loc} junction alli wrong side driving tumba danger aagthide",
    ]),
    ("Traffic", "Medium", "traffic congestion", [
        "{loc} {lm} hatra daily evening heavy traffic jam {dur} inda",
        "Signal timing sari illa {loc} alli {dur} inda queue tumbide",
        "Illegal cab parking on {loc} road {dur} aaytu",
    ]),
    ("Traffic", "Low", "faded zebra crossing", [
        "{loc} {lm} hatra zebra crossing paint hogide",
        "No parking board biddogide {loc} near",
    ]),
    # Parks
    ("Parks", "High", "fallen tree branch", [
        "{loc} park alli big tree branch murdu biddide walking track block",
        "{loc} park gate electric light wire loose ide kids danger",
    ]),
    ("Parks", "Medium", "broken park equipment", [
        "{loc} park alli kids swing broken aagi {dur} aaytu repair maadi",
        "{loc} park lights {dur} inda work aagthilla evening dark",
        "Park fountain leak aagthide {loc} alli {dur} inda",
    ]),
    ("Parks", "Low", "overgrown grass", [
        "{loc} park alli grass tumba beldide cut maadi",
        "Walking path bench paint hogide {loc} park",
        "{loc} park dustbin full ide clean maadi",
    ]),
    # Other
    ("Other", "High", "stray dog attack", [
        "{loc} {lm} hatra aggressive stray dogs kids mele attack madthive urgent",
        "Illegal construction debris road block aagide {loc} near",
    ]),
    ("Other", "Medium", "noise nuisance", [
        "{loc} alli night 11pm mele loud construction noise {dur} inda",
        "Stray dog menace jasti aagide {loc} {lm} hatra {dur} aaytu",
    ]),
    ("Other", "Low", "illegal flex banner", [
        "{loc} {lm} hatra illegal flex banner haakidare remove maadi",
        "Old poster wall mele tumba ide {loc} alli",
    ]),
]

NOISE_REPLACEMENTS = {
    "pothole": ["pothole", "pothol", "pot hole", "Pothole"],
    "hatra": ["hatra", "hatira", "htra", "near"],
    "aaytu": ["aaytu", "aytu", "aithu", "hogide"],
    "neeru": ["neeru", "neru", "water", "neer"],
    "illa": ["illa", "ila", "no"],
    "streetlight": ["streetlight", "street light", "streelight", "light"],
    "bega": ["bega", "begaa", "fast", "asap"],
    "tumba": ["tumba", "thumba", "very", "full"],
    "kasa": ["kasa", "kasaa", "garbage", "trash"],
    "gundi": ["gundi", "gundii", "pothole"],
}

EMOJIS = ["", "", "", "", " 😡", " ⚠️", " 🙏", " 🚧", " 💧", " 💡"]
PII_SNIPPETS = [
    "", "", "", "", "", "", "",
    "@BBMPCOMM ", "@blrcitytraffic ", "Call 9876543210 ",
    "Contact +91 98450 11223 ", "mail citizen@example.com ",
]
DURATIONS = ["3 days", "4 days", "5 days", "1 week", "10 days", "2 weeks"]


def _inject_noise(text: str, rng: random.Random) -> str:
    words = text.split()
    out = []
    for w in words:
        lw = w.lower()
        if lw in NOISE_REPLACEMENTS and rng.random() < 0.35:
            out.append(rng.choice(NOISE_REPLACEMENTS[lw]))
        else:
            out.append(w)
    res = " ".join(out)
    if rng.random() < 0.12:
        res = res.lower()
    res += rng.choice(EMOJIS)
    return res.strip()


def _build_bio_tags(tokens: list[str], loc: str, lm: str, issue: str) -> list[str]:
    tags = ["O"] * len(tokens)
    lower_tokens = [t.lower().strip(".,!?") for t in tokens]

    def _mark_phrase(phrase: str, label: str) -> None:
        if not phrase:
            return
        p_words = phrase.lower().split()
        n = len(p_words)
        for i in range(len(lower_tokens) - n + 1):
            if lower_tokens[i : i + n] == p_words and all(t == "O" for t in tags[i : i + n]):
                tags[i] = f"B-{label}"
                for j in range(1, n):
                    tags[i + j] = f"I-{label}"
                break

    _mark_phrase(loc, "LOCATION")
    _mark_phrase(lm, "LANDMARK")
    _mark_phrase(issue, "ISSUE")
    # Also tag common Kannada/English issue keywords if exact issue phrase wasn't matched
    if all(not t.endswith("ISSUE") for t in tags):
        issue_kw = {"pothole", "pothol", "gundi", "gundii", "neeru", "neru", "water",
                    "manhole", "drain", "drainage", "gutter", "wire", "streetlight",
                    "streelight", "kasa", "garbage", "signal", "traffic", "park", "stray"}
        for i, tok in enumerate(lower_tokens):
            if tok in issue_kw and tags[i] == "O":
                tags[i] = "B-ISSUE"
                break
    return tags


def generate_dataset(n_total: int = 1000, seed: int = SEED) -> dict[str, Any]:
    """Generate 1,000 scrubbed code-mixed posts, BIO tags, agreement stats, and splits."""
    set_seed(seed)
    rng = random.Random(seed)

    gaz_rows = read_csv_rows(DATA_DIR / "gazetteer.csv")
    localities = [r["locality"] for r in gaz_rows]

    records: list[dict[str, str]] = []
    bio_records: list[dict[str, Any]] = []

    # First generate ~160 clean seed-style posts (covering all templates & departments)
    post_idx = 1
    while len(records) < n_total:
        dept, urg, issue, tmpl_list = TEMPLATES[(post_idx - 1) % len(TEMPLATES)]
        tmpl = rng.choice(tmpl_list)
        loc = rng.choice(localities)
        lm = rng.choice(LANDMARKS) if "{lm}" in tmpl else ""
        dur = rng.choice(DURATIONS)
        pii = rng.choice(PII_SNIPPETS) if post_idx > 160 else ""

        raw_unscrubbed = (pii + tmpl.format(loc=loc, lm=lm, dur=dur)).strip()
        if post_idx > 160:
            raw_unscrubbed = _inject_noise(raw_unscrubbed, rng)

        text_raw = scrub_pii(raw_unscrubbed)

        records.append(
            {
                "post_id": f"PS2_{post_idx:04d}",
                "text_raw": text_raw,
                "location": loc,
                "landmark": lm,
                "issue_type": issue,
                "department": dept,
                "urgency": urg,
                "source": "synthetic",
                "annotator_1": "",
                "annotator_2": "",
            }
        )

        if len(bio_records) < 200:
            tokens = text_raw.split()
            tags = _build_bio_tags(tokens, loc, lm, issue)
            bio_records.append(
                {
                    "post_id": f"PS2_{post_idx:04d}",
                    "tokens": tokens,
                    "tags": tags,
                }
            )
        post_idx += 1

    # Simulate double-labelling on first 200 posts (clearly marked as simulated placeholder)
    for i in range(200):
        gold_dept = records[i]["department"]
        gold_urg = records[i]["urgency"]
        a1_dept = gold_dept if rng.random() < 0.92 else rng.choice(DEPARTMENTS)
        a2_dept = gold_dept if rng.random() < 0.91 else rng.choice(DEPARTMENTS)
        a1_urg = gold_urg if rng.random() < 0.90 else rng.choice(URGENCY_LEVELS)
        a2_urg = gold_urg if rng.random() < 0.89 else rng.choice(URGENCY_LEVELS)
        records[i]["annotator_1"] = f"{a1_dept}|{a1_urg}"
        records[i]["annotator_2"] = f"{a2_dept}|{a2_urg}"

    a1_depts = [r["annotator_1"].split("|")[0] for r in records[:200]]
    a2_depts = [r["annotator_2"].split("|")[0] for r in records[:200]]
    a1_urgs = [r["annotator_1"].split("|")[1] for r in records[:200]]
    a2_urgs = [r["annotator_2"].split("|")[1] for r in records[:200]]

    kappa_dept = float(cohen_kappa_score(a1_depts, a2_depts))
    kappa_urg = float(cohen_kappa_score(a1_urgs, a2_urgs))

    # Save full processed dataset
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "post_id",
        "text_raw",
        "location",
        "landmark",
        "issue_type",
        "department",
        "urgency",
        "source",
        "annotator_1",
        "annotator_2",
    ]
    write_csv_rows(PROCESSED_DIR / "complaints.csv", records, fieldnames)

    with open(PROCESSED_DIR / "bio_tagged.jsonl", "w", encoding="utf-8") as f:
        for item in bio_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Stratified 70/15/15 split
    strat_key = [f"{r['department']}__{r['urgency']}" for r in records]
    train_rows, temp_rows, _, temp_strat = train_test_split(
        records, strat_key, test_size=0.30, random_state=seed, stratify=strat_key
    )
    val_rows, test_rows = train_test_split(
        temp_rows, test_size=0.50, random_state=seed, stratify=temp_strat
    )

    write_csv_rows(SPLITS_DIR / "train.csv", train_rows, fieldnames)
    write_csv_rows(SPLITS_DIR / "val.csv", val_rows, fieldnames)
    write_csv_rows(SPLITS_DIR / "test.csv", test_rows, fieldnames)

    agreement = {
        "n_double_labelled": 200,
        "simulated_placeholder": True,
        "note": "Simulated dual annotations for pipeline verification; replace with human labeller columns.",
        "cohen_kappa_department": round(kappa_dept, 4),
        "cohen_kappa_urgency": round(kappa_urg, 4),
        "n_total": len(records),
        "synthetic_share": 1.0,
        "splits": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "department_counts": dict(Counter(r["department"] for r in records)),
        "urgency_counts": dict(Counter(r["urgency"] for r in records)),
    }
    with open(PROCESSED_DIR / "agreement_report.json", "w", encoding="utf-8") as f:
        json.dump(agreement, f, indent=2)

    return agreement
