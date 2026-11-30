"""Classical normalisation: lexicon + char n-gram LID, edit-distance spell fix, slang & Roman->Kannada."""

from __future__ import annotations

import math
import re
from collections import Counter

from src.normalise.kannada_translit import to_roman

KANNADA_SLANG: dict[str, tuple[str, str]] = {
        # Kannada number words: (numeric representation, Kannada script)
    "ondu": ("1", "ಒಂದು"),
    "ondhu": ("1", "ಒಂದು"),

    "eradu": ("2", "ಎರಡು"),
    "yeradu": ("2", "ಎರಡು"),
    "yeraḍu": ("2", "ಎರಡು"),

    "mooru": ("3", "ಮೂರು"),
    "muru": ("3", "ಮೂರು"),

    "naalku": ("4", "ನಾಲ್ಕು"),
    "nalku": ("4", "ನಾಲ್ಕು"),

    "aidu": ("5", "ಐದು"),
    "aaydu": ("5", "ಐದು"),

    "aaru": ("6", "ಆರು"),
    "aru": ("6", "ಆರು"),

    "elu": ("7", "ಏಳು"),
    "yelu": ("7", "ಏಳು"),

    "entu": ("8", "ಎಂಟು"),
    "ombattu": ("9", "ಒಂಬತ್ತು"),
    "hattu": ("10", "ಹತ್ತು"),
    # roman_word: (english_gloss, kannada_script)
    "hatra": ("near", "ಹತ್ತಿರ"),
    "hatira": ("near", "ಹತ್ತಿರ"),
    "htra": ("near", "ಹತ್ತಿರ"),
    "pakka": ("beside", "ಪಕ್ಕ"),
    "aaytu": ("happened", "ಆಯಿತು"),
    "aytu": ("happened", "ಆಯಿತು"),
    "aithu": ("happened", "ಆಯಿತು"),
    "aagide": ("has become", "ಆಗಿದೆ"),
    "aagthide": ("is happening", "ಆಗುತ್ತಿದೆ"),
    "aagthilla": ("is not happening", "ಆಗುತ್ತಿಲ್ಲ"),
    "aagbahudu": ("might happen", "ಆಗಬಹುದು"),
    "illa": ("no", "ಇಲ್ಲ"),
    "ila": ("no", "ಇಲ್ಲ"),
    "ide": ("is there", "ಇದೆ"),
    "idhe": ("is there", "ಇದೆ"),
    "bega": ("quickly", "ಬೇಗ"),
    "begaa": ("quickly", "ಬೇಗ"),
    "nodi": ("look", "ನೋಡಿ"),
    "neeru": ("water", "ನೀರು"),
    "neru": ("water", "ನೀರು"),
    "neer": ("water", "ನೀರು"),
    "kasa": ("garbage", "ಕಸ"),
    "kasaa": ("garbage", "ಕಸ"),
    "gundi": ("pothole", "ಗುಂಡಿ"),
    "gundii": ("pothole", "ಗುಂಡಿ"),
    "daari": ("road", "ದಾರಿ"),
    "tumba": ("very", "ತುಂಬಾ"),
    "thumba": ("very", "ತುಂಬಾ"),
    "inda": ("since", "ಇಂದ"),
    "alli": ("there", "ಅಲ್ಲಿ"),
    "mele": ("on", "ಮೇಲೆ"),
    "kelage": ("below", "ಕೆಳಗೆ"),
    "maadi": ("do", "ಮಾಡಿ"),
    "madilla": ("not done", "ಮಾಡಿಲ್ಲ"),
    "madthilla": ("not doing", "ಮಾಡುತ್ತಿಲ್ಲ"),
    "madthidare": ("are doing", "ಮಾಡುತ್ತಿದ್ದಾರೆ"),
    "madbeku": ("must do", "ಮಾಡಬೇಕು"),
    "barthide": ("is coming", "ಬರುತ್ತಿದೆ"),
    "barthilla": ("not coming", "ಬರುತ್ತಿಲ್ಲ"),
    "banni": ("come", "ಬನ್ನಿ"),
    "biddide": ("has fallen", "ಬಿದ್ದಿದೆ"),
    "biddogide": ("has fallen", "ಬಿದ್ದೋಗಿದೆ"),
    "biddhogthave": ("are falling", "ಬಿದ್ದುಹೋಗುತ್ತವೆ"),
    "biddhogbahudu": ("might fall", "ಬಿದ್ದುಹೋಗಬಹುದು"),
    "hogide": ("is gone", "ಹೋಗಿದೆ"),
    "murdu": ("broken", "ಮುರಿದು"),
    "tumbide": ("is filled", "ತುಂಬಿದೆ"),
    "kanalla": ("not visible", "ಕಾಣಲ್ಲ"),
    "nodthilla": ("not looking", "ನೋಡುತ್ತಿಲ್ಲ"),
    "yaaru": ("nobody", "ಯಾರು"),
    "ellavu": ("everything", "ಎಲ್ಲವೂ"),
    "swalpa": ("a little", "ಸ್ವಲ್ಪ"),
    "kammi": ("low", "ಕಮ್ಮಿ"),
    "jasti": ("more", "ಜಾಸ್ತಿ"),
    "makkalu": ("children", "ಮಕ್ಕಳು"),
    "bhaya": ("fear", "ಭಯ"),
    "aagutte": ("happens", "ಆಗುತ್ತದೆ"),
    "kashta": ("difficulty", "ಕಷ್ಟ"),
    "sari": ("proper", "ಸರಿ"),
    "beldide": ("has grown", "ಬೆಳೆದಿದೆ"),
    "haakidare": ("have put", "ಹಾಕಿದ್ದಾರೆ"),
    "nintide": ("is standing", "ನಿಂತಿದೆ"),
    "beku": ("needed", "ಬೇಕು"),
    "kelasa": ("work", "ಕೆಲಸ"),
}

ENGLISH_VOCAB: dict[str, int] = {
    w: 10
    for w in [
        "silk", "board", "koramangala", "indiranagar", "whitefield", "hebbal",
        "puram", "jayanagar", "electronic", "city", "marathahalli", "btm",
        "layout", "hsr", "malleswaram", "rajajinagar", "yelahanka", "banashankari",
        "nagar", "mg", "road", "majestic", "shivajinagar", "vijayanagar",
        "bellandur", "sarjapur", "basavanagudi", "ulsoor", "domlur", "kengeri",
        "peenya", "yeshwanthpur", "bommanahalli", "banaswadi", "hennur",
        "thanisandra", "frazer", "town", "sadashivanagar", "richmond", "wilson",
        "garden", "lalbagh", "cubbon", "park", "tin", "factory", "madiwala",
        "kudlu", "gate", "nagavara", "bus", "stop", "flyover", "metro",
        "station", "signal", "circle", "cross", "main", "temple", "school",
        "hospital", "market", "bridge", "underpass", "junction", "water",
        "tank", "pothole", "huge", "big", "small", "bikes", "fix", "dangerous",
        "night", "cave", "accident", "urgent", "full", "heavy", "risk",
        "days", "week", "weeks", "problem", "footpath", "tiles", "broken",
        "tar", "dust", "uneven", "repair", "speed", "breaker", "paint",
        "side", "bwssb", "pipe", "burst", "whole", "area", "sewage", "mix",
        "dirty", "tap", "check", "supply", "irregular", "please", "help",
        "pressure", "leak", "waste", "minor", "valve", "morning", "timing",
        "late", "manhole", "open", "danger", "drainage", "overflow", "flood",
        "storm", "drain", "block", "waterlogging", "lid", "immediate",
        "replace", "gutter", "bad", "smell", "clean", "mosquito", "silt",
        "cover", "loose", "live", "wire", "hang", "transformer", "spark",
        "fire", "electric", "pole", "bend", "anytime", "current", "cut",
        "streetlights", "streetlight", "street", "light", "work", "dark",
        "frequent", "power", "one", "blink", "box", "door", "lock",
        "garbage", "pile", "stink", "medical", "plastic", "smoke", "dead",
        "animal", "clear", "collect", "auto", "dustbin", "dry", "leaves",
        "sweep", "extra", "traffic", "jam", "total", "gridlock", "off",
        "police", "wrong", "driving", "daily", "evening", "queue", "illegal",
        "cab", "parking", "zebra", "crossing", "no", "tree", "branch",
        "walking", "track", "kids", "swing", "lights", "fountain", "grass",
        "bench", "aggressive", "stray", "dogs", "dog", "attack", "construction",
        "debris", "loud", "noise", "menace", "flex", "banner", "remove",
        "old", "poster", "wall", "in", "on", "at", "near", "and", "for", "the",
        "a", "is", "are", "from", "with", "since", "very", "fast", "asap", "throat"
    ]
}

SPELL_FREQ: Counter[str] = Counter(ENGLISH_VOCAB)
for _kw in KANNADA_SLANG:
    SPELL_FREQ[_kw] = 12
SPELL_FREQ["pothole"] = 50
SPELL_FREQ["streetlight"] = 45
SPELL_FREQ["hatra"] = 45
SPELL_FREQ["neeru"] = 45
SPELL_FREQ["gundi"] = 40
SPELL_FREQ["kasa"] = 40
SPELL_FREQ["aaytu"] = 40
SPELL_FREQ["manhole"] = 35
SPELL_FREQ["garbage"] = 35
SPELL_FREQ["traffic"] = 35


def _char_ngrams(word: str, n: int = 3) -> list[str]:
    padded = f"^{word.lower()}$"
    if len(padded) < n:
        return [padded]
    return [padded[i : i + n] for i in range(len(padded) - n + 1)]


def _build_ngram_counts(words: list[str]) -> Counter[str]:
    c: Counter[str] = Counter()
    for w in words:
        c.update(_char_ngrams(w, 3))
    return c


_KN_NGRAMS = _build_ngram_counts(list(KANNADA_SLANG.keys()))
_EN_NGRAMS = _build_ngram_counts(list(ENGLISH_VOCAB.keys()))
_KN_TOTAL = sum(_KN_NGRAMS.values()) + len(_KN_NGRAMS) + 1
_EN_TOTAL = sum(_EN_NGRAMS.values()) + len(_EN_NGRAMS) + 1


def _edit_distance(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 2:
        return 3
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, start=1):
            cur = dp[j]
            if ca == cb:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def correct_spelling(word: str) -> str:
    """Return frequency-ranked edit-distance<=1/2 correction if known."""
    lw = word.lower()
    # Words of <= 4 letters are too short to correct safely ("call" -> "wall").
    if lw in SPELL_FREQ or len(lw) <= 4 or not lw.isalpha():
        return lw
    best_word = lw
    best_score = (-1, -1)  # (-distance, freq)
    for cand, freq in SPELL_FREQ.items():
        if abs(len(cand) - len(lw)) > 2:
            continue
        d = _edit_distance(lw, cand)
        if d <= 2:
            score = (-d, freq)
            if score > best_score:
                best_score = score
                best_word = cand
    return best_word


_LID_MODEL: object | None = None
_LID_TRIED = False


def _lid_model():
    """Lazy-load models/lid_coli.pkl (built by src/eval_coli.py); None if absent."""
    global _LID_MODEL, _LID_TRIED
    if not _LID_TRIED:
        _LID_TRIED = True
        try:
            import pickle
            from pathlib import Path

            path = Path(__file__).resolve().parents[2] / "models" / "lid_coli.pkl"
            if path.exists():
                with open(path, "rb") as f:
                    _LID_MODEL = pickle.load(f)
        except Exception:
            _LID_MODEL = None
    return _LID_MODEL


def identify_word_lang(word: str) -> str:
    """Identify word language ('en', 'kn', or 'other') using lexicons + char 3-gram fallback."""
    if not re.search(r"[A-Za-z]", word):
        return "other"
    if word.startswith("<") and word.endswith(">"):
        return "other"
    lw = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", word).lower()
    if not lw:
        return "other"
    if lw in KANNADA_SLANG:
        return "kn"
    if lw in ENGLISH_VOCAB:
        return "en"

    # Unknown and not word-like (e.g. "jj", "xyz", "hmm"): do not guess a language.
    if len(lw) <= 2 or not re.search(r"[aeiou]", lw):
        return "other"

    # Trained char n-gram LID (human-labelled CoLI-Kanglish words), if available: 0.94 vs 0.60 accuracy
    # for the lexicon/trigram heuristic on human-labelled test words (python -m src.eval_coli).
    model = _lid_model()
    if model is not None:
        return str(model.predict([lw])[0])
    # Character 3-gram log-likelihood fallback
    grams = _char_ngrams(lw, 3)
    kn_ll = sum(math.log((_KN_NGRAMS[g] + 0.5) / _KN_TOTAL) for g in grams)
    en_ll = sum(math.log((_EN_NGRAMS[g] + 0.5) / _EN_TOTAL) for g in grams)
    return "kn" if kn_ll > en_ll else "en"


def normalise(text: str) -> dict[str, object]:
    """Normalise code-mixed text with word-level LID, spell fix, and slang/translit."""
    # Kannada script / digits -> Roman first; previously Kannada-script tokens were silently dropped.
    raw_tokens = to_roman(text).strip().split()
    lang_tags: list[tuple[str, str]] = []
    clean_tokens: list[str] = []
    kn_script_tokens: list[str] = []

    for tok in raw_tokens:
        if tok.startswith("<") and tok.endswith(">"):
            lang_tags.append((tok, "other"))
            clean_tokens.append(tok)
            kn_script_tokens.append(tok)
            continue

        stripped = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", tok)
        if not stripped:
            lang_tags.append((tok, "other"))
            continue

        corrected = correct_spelling(stripped)
        lang = identify_word_lang(corrected)
        lang_tags.append((stripped, lang))

        if corrected in KANNADA_SLANG:
            gloss, kn_script = KANNADA_SLANG[corrected]
            clean_tokens.append(gloss)
            kn_script_tokens.append(kn_script)
        else:
            clean_tokens.append(corrected)
            kn_script_tokens.append(corrected)

    return {
        "text_clean": " ".join(clean_tokens),
        "lang_tags": lang_tags,
        "kannada_translit": " ".join(kn_script_tokens),
    }
