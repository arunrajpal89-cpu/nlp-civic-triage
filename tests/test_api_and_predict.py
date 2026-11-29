"""End-to-end tests for FastAPI endpoints and predict.py."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.api import app
from predict import SUBMISSION_COLUMNS, predict_file
from src.io_utils import read_csv_rows

client = TestClient(app)


def test_triage_endpoint() -> None:
    resp = client.post(
        "/triage",
        json={"text": "Silk Board hatra pothole 3 days aaytu @BBMP", "track": "classical"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["department"] == "Roads"
    assert data["location"] == "Silk Board"
    assert "<USER>" in data["text_raw"]
    assert isinstance(data["lang_tags"], list)


def test_complaints_and_clusters() -> None:
    r1 = client.get("/complaints", params={"department": "Roads"})
    assert r1.status_code == 200
    assert len(r1.json()) > 0

    r2 = client.get("/clusters")
    assert r2.status_code == 200
    assert len(r2.json()) > 0


def test_results_endpoint() -> None:
    r = client.get("/results")
    assert r.status_code == 200
    assert len(r.json()) > 0


def test_predict_cli(tmp_path: Path) -> None:
    out_csv = tmp_path / "pred.csv"
    n = predict_file("data/splits/test.csv", str(out_csv), track="classical")
    assert n == 150
    rows = read_csv_rows(out_csv)
    assert len(rows) == 150
    assert list(rows[0].keys()) == SUBMISSION_COLUMNS
