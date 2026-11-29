"""Tests for the input validity gate and its API/predict integration."""

from fastapi.testclient import TestClient

from app.api import app
from src.normalise.classical import identify_word_lang
from src.validity import check_validity

client = TestClient(app)


def test_gibberish_is_rejected() -> None:
    for text in ["jj", "", "   ", "🙏🙏🙏", "????", "aaaaaa", "123456"]:
        assert check_validity(text)["status"] == "rejected", text


def test_chit_chat_needs_review() -> None:
    for text in ["hello", "asdf qwerty", "subscribe to my channel"]:
        assert check_validity(text)["status"] == "needs_review", text


def test_real_complaints_pass() -> None:
    for text in ["Silk Board hatra huge pothole, 3 days aaytu", "no water", "current illa",
                 "live wire hanging", "ಕಸ ತುಂಬಾ ಇದೆ ರಸ್ತೆಯಲ್ಲಿ, yaaru clear madtilla"]:
        assert check_validity(text)["status"] == "ok", text


def test_unknown_short_word_is_not_tagged_kannada() -> None:
    assert identify_word_lang("jj") == "other"
    assert identify_word_lang("hatra") == "kn"


def test_api_rejects_without_duplicates() -> None:
    data = client.post("/triage", json={"text": "jj", "track": "classical"}).json()
    assert data["status"] == "rejected"
    assert data["similar_complaints"] == []
    assert data["cluster_id"] is None


def test_api_ok_complaint_has_status() -> None:
    data = client.post("/triage", json={"text": "Silk Board hatra pothole 3 days aaytu"}).json()
    assert data["status"] == "ok" and data["department"] == "Roads"
