"""Privacy scrubbing utilities for civic complaint posts.

Replaces @handles, phone numbers, and email addresses with <USER>, <PHONE>,
and <EMAIL> before any data is stored or passed downstream.
"""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
_HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,30}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?91[\s-]?)?(?:0[\s-]?)?[6-9]\d{4}[\s-]?\d{5}\b"
    r"|(?<!\w)(?:\+?91[\s-]?)?\d{3}[\s-]?\d{3}[\s-]?\d{4}\b"
)


def scrub_pii(text: str) -> str:
    """Replace emails, @handles, and phone numbers with placeholder tokens."""
    if not text:
        return ""
    cleaned = _EMAIL_RE.sub("<EMAIL>", text)
    cleaned = _HANDLE_RE.sub("<USER>", cleaned)
    cleaned = _PHONE_RE.sub("<PHONE>", cleaned)
    return cleaned
