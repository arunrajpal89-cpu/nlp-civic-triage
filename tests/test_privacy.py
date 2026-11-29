"""Unit tests for src/privacy.py."""

from src.privacy import scrub_pii


def test_scrub_handle() -> None:
    assert scrub_pii("Hey @bbmp_official fix Silk Board") == "Hey <USER> fix Silk Board"


def test_scrub_email() -> None:
    out = scrub_pii("Mail me at citizen.blr@gmail.com asap")
    assert out == "Mail me at <EMAIL> asap"


def test_scrub_phone_indian_formats() -> None:
    assert scrub_pii("Call +91 98765 43210 now") == "Call <PHONE> now"
    assert scrub_pii("Ph: 9845012345") == "Ph: <PHONE>"
    assert scrub_pii("Contact 080-22223333 or 99887-76655") == "Contact 080-22223333 or <PHONE>"


def test_scrub_combined() -> None:
    raw = "@BengaluruTraffic pothole near HSR! Call 9876543210 or test@example.org"
    expected = "<USER> pothole near HSR! Call <PHONE> or <EMAIL>"
    assert scrub_pii(raw) == expected


def test_scrub_empty() -> None:
    assert scrub_pii("") == ""
