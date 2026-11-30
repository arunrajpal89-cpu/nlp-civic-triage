"""Tests for citizen reply drafting, priority rules, location resolver, and predict.py stability."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from predict import SUBMISSION_COLUMNS, predict_file
from src.config import SPLITS_DIR
from src.extract.location_resolver import resolve_location
from src.pipeline import triage
from src.priority import DEPT_RANK, compute_priority
from src.reply import classical as cls_reply
from src.reply import transformer as trn_reply
from src.reply.style import compute_style, detect_script


def test_style_mostly_english() -> None:
    text = "No water in Whitefield for 3 days"
    st = compute_style(text)
    assert st["style"] == "mostly_english"
    assert st["script"] == "Roman"
    assert st["kannada_share"] < 0.15


def test_style_mixed_kanglish() -> None:
    text = "Silk Board hatra huge pothole bikes skid aagthive"
    st = compute_style(text)
    assert st["style"] == "mixed_kanglish"
    assert st["script"] == "Roman"
    assert 0.15 <= st["kannada_share"] <= 0.60


def test_style_mostly_kannada() -> None:
    text = "namma area alli neeru barthilla tumba kashta aagide bega nodi"
    st = compute_style(text)
    assert st["style"] == "mostly_kannada"
    assert st["script"] == "Roman"
    assert st["kannada_share"] > 0.60


def test_style_and_reply_kannada_script(monkeypatch) -> None:
    text = "ನಮ್ಮ ಏರಿಯಾದಲ್ಲಿ ೩ ದಿನದಿಂದ ನೀರಿಲ್ಲ"
    st = compute_style(text)
    assert st["style"] == "kannada_script"
    assert st["script"] == "Kannada"

    monkeypatch.setenv("REPLY", "1")
    res_cls = triage(text, track="classical", post_id="TEST-KN-1")
    assert detect_script(res_cls["reply"]) == "Kannada"

    res_trn = trn_reply.reply(text, res_cls, post_id="TEST-KN-1")
    assert detect_script(res_trn["reply"]) == "Kannada"


def test_rejected_post_gets_request_for_detail(monkeypatch) -> None:
    monkeypatch.setenv("REPLY", "1")
    res = triage("jj", track="classical", post_id="TEST-REJ-1")
    assert res["status"] == "rejected"
    assert "reply" in res and len(res["reply"]) > 10
    assert "details" in res["reply"].lower() or "detail" in res["reply"].lower()


def test_safety_high_adds_1533_and_preserves_spelling() -> None:
    text = "HSR Layout hatra open manhole ide tumba danger neeru barthide"
    tri = triage(text, track="classical", post_id="TEST-SAF-1")
    out = cls_reply.reply(text, tri, post_id="TEST-SAF-1")
    assert "1533" in out["reply"]
    assert "neer " not in out["reply"].lower()


def test_predict_without_with_reply_is_unchanged(tmp_path: Path) -> None:
    sample_in = tmp_path / "in.csv"
    sample_in.write_text(
        "post_id,text_raw\n"
        "P1,Silk Board hatra huge pothole bikes skid aagthive\n"
        "P2,No water in Whitefield for 3 days\n",
        encoding="utf-8",
    )
    out_default_a = tmp_path / "out_a.csv"
    out_default_b = tmp_path / "out_b.csv"
    out_with_reply = tmp_path / "out_reply.csv"

    predict_file(str(sample_in), str(out_default_a), track="classical")
    predict_file(str(sample_in), str(out_default_b), track="classical", with_reply=False)
    assert out_default_a.read_bytes() == out_default_b.read_bytes()

    header = out_default_a.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header == SUBMISSION_COLUMNS

    predict_file(str(sample_in), str(out_with_reply), track="classical", with_reply=True)
    header_reply = out_with_reply.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header_reply == [*SUBMISSION_COLUMNS, "reply"]


def test_priority_rules_and_location_resolver() -> None:
    assert DEPT_RANK["Water supply"] < DEPT_RANK["Drainage"] < DEPT_RANK["Electricity and streetlights"]
    p = compute_priority(
        "Pothole unresolved for 45 days and getting worse",
        "Roads",
        "Medium",
        unresolved=True,
        consecutive_report=True,
    )
    assert p["priority"] == "High"
    assert p["escalated"] is True

    loc_typo = resolve_location("no water in koramangla", "", "no water in koramangla")
    assert loc_typo["location"] == "Koramangala"
    assert loc_typo["method"] == "spell_check"


def test_dashboard_endpoints_for_4_samples() -> None:
    from app.api import app

    client = TestClient(app)
    samples = [
        "Silk Board hatra huge pothole bikes skid aagthive",
        "No water in Whitefield for 3 days",
        "ನಮ್ಮ ಏರಿಯಾದಲ್ಲಿ ೩ ದಿನದಿಂದ ನೀರಿಲ್ಲ",
        "jj",
    ]
    for txt in samples:
        r = client.post("/triage", json={"text": txt, "track": "classical"})
        assert r.status_code == 200
        body = r.json()
        assert body.get("reply"), f"Missing reply for {txt!r}"
        assert body.get("reply_style", {}).get("label")

    assert client.get("/gazetteer").status_code == 200
    assert client.get("/departments").status_code == 200
    assert client.get("/priority-hierarchy").status_code == 200
    assert client.get("/admin-review").status_code == 200

    # Automatic consecutive-report tracking (no user checkboxes/flags)
    r1 = client.post("/triage", json={"text": "Minor pothole near Kengeri bus stop"})
    r2 = client.post("/triage", json={"text": "Pothole near Kengeri bus stop still not fixed"})
    assert r1.status_code == 200 and r2.status_code == 200
    assert r2.json()["consecutive_reports"] >= 2
    assert r2.json()["priority_info"]["escalation_triggered"] is True
