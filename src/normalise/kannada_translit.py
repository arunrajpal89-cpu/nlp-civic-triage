"""Kannada script -> Roman (the way people type Kanglish), plus Kannada digits -> 0-9.

    to_roman("೩ ದಿನದಿಂದ ನೀರಿಲ್ಲ")  ->  "3 dinadinda neerilla"

Used before classification so Kannada-script posts are seen like Romanised ones (the classical normaliser
previously dropped Kannada-script tokens entirely). Spelling follows common Kanglish typing (ee/oo for long
vowels, ch, sh), not a scholarly scheme. Text without Kannada characters is returned unchanged.
"""

from __future__ import annotations

import re

KANNADA = re.compile(r"[ಀ-೿]")
VIRAMA, ANUSVARA, VISARGA = "್", "ಂ", "ಃ"

VOWELS = {"ಅ": "a", "ಆ": "aa", "ಇ": "i", "ಈ": "ee", "ಉ": "u", "ಊ": "oo", "ಋ": "ru", "ಎ": "e", "ಏ": "e",
          "ಐ": "ai", "ಒ": "o", "ಓ": "o", "ಔ": "au"}
SIGNS = {"ಾ": "aa", "ಿ": "i", "ೀ": "ee", "ು": "u", "ೂ": "oo", "ೃ": "ru", "ೆ": "e", "ೇ": "e", "ೈ": "ai",
         "ೊ": "o", "ೋ": "o", "ೌ": "au"}
CONSONANTS = {"ಕ": "k", "ಖ": "kh", "ಗ": "g", "ಘ": "gh", "ಙ": "n", "ಚ": "ch", "ಛ": "chh", "ಜ": "j", "ಝ": "jh",
              "ಞ": "n", "ಟ": "t", "ಠ": "th", "ಡ": "d", "ಢ": "dh", "ಣ": "n", "ತ": "t", "ಥ": "th", "ದ": "d",
              "ಧ": "dh", "ನ": "n", "ಪ": "p", "ಫ": "ph", "ಬ": "b", "ಭ": "bh", "ಮ": "m", "ಯ": "y", "ರ": "r",
              "ಱ": "r", "ಲ": "l", "ವ": "v", "ಶ": "sh", "ಷ": "sh", "ಸ": "s", "ಹ": "h", "ಳ": "l", "ೞ": "l",
              "ಫ಼": "f", "ಜ಼": "z"}
DIGITS = {chr(0x0CE6 + i): str(i) for i in range(10)}


def to_roman(text: str) -> str:
    if not text or not KANNADA.search(text):
        return text
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        two = text[i:i + 2]
        if two in CONSONANTS:                      # nukta forms
            cons, i = CONSONANTS[two], i + 2
        elif ch in CONSONANTS:
            cons, i = CONSONANTS[ch], i + 1
        else:
            cons = None
        if cons is not None:
            nxt = text[i] if i < n else ""
            if nxt == VIRAMA:
                out.append(cons)
                i += 1
            elif nxt in SIGNS:
                out.append(cons + SIGNS[nxt])
                i += 1
            else:
                out.append(cons + "a")             # inherent vowel
            continue
        if ch in VOWELS:
            out.append(VOWELS[ch])
        elif ch in SIGNS:
            out.append(SIGNS[ch])
        elif ch == ANUSVARA:
            nxt = text[i + 1] if i + 1 < n else ""
            out.append("m" if nxt in "ಪಫಬಭಮ" or nxt not in CONSONANTS else "n")   # ತುಂಬಾ -> tumbaa
        elif ch == VISARGA:
            out.append("h")
        elif ch in DIGITS:
            out.append(DIGITS[ch])
        elif ch in ("‌", "‍", VIRAMA):   # zero-width joiners / stray virama
            pass
        else:
            out.append(ch)
        i += 1
    return "".join(out)
