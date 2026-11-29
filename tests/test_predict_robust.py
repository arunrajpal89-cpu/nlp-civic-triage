"""Robustness tests for predict.py: odd columns, bad rows, and the safety net."""

from pathlib import Path

import predict
from predict import SUBMISSION_COLUMNS, predict_file
from src.io_utils import read_csv_rows

EDGE_CSV = (
    "Tweet_ID,Tweet\n"
    "a1,\"Silk Board hatra pothole 3 days aaytu\"\n"
    "a2,live wire road mele bidde ide near Koramangala school\n"
    "a3,\"Open Manhole near Jayanagar, very dangerous\"\n"
    "a4,livewire hanging at BTM\n"
    "a5,fireworks were nice yesterday\n"
    "a6,\n"
    "a7,🙏🙏🙏\n"
    "a8,ಕಸ ತುಂಬಾ ಇದೆ ರಸ್ತೆಯಲ್ಲಿ\n"
)


def _write(tmp_path: Path) -> Path:
    p = tmp_path / "edge.csv"
    p.write_text(EDGE_CSV, encoding="utf-8-sig")  # BOM on purpose
    return p


def test_autodetects_columns_and_handles_edge_rows(tmp_path: Path) -> None:
    out = tmp_path / "pred.csv"
    assert predict_file(str(_write(tmp_path)), str(out)) == 8
    rows = read_csv_rows(out)
    assert list(rows[0].keys()) == SUBMISSION_COLUMNS
    assert [r["post_id"] for r in rows] == [f"a{i}" for i in range(1, 9)]


def test_safety_net_forces_high(tmp_path: Path) -> None:
    out = tmp_path / "pred.csv"
    predict_file(str(_write(tmp_path)), str(out))
    urg = {r["post_id"]: r["urgency"] for r in read_csv_rows(out)}
    assert urg["a2"] == urg["a3"] == urg["a4"] == "High"


def test_fireworks_not_matched() -> None:
    assert predict.SAFETY_RE.search("fireworks were nice") is None
    assert predict.SAFETY_RE.search("transformer FIRE near park")


def test_bad_row_uses_fallback(tmp_path: Path, monkeypatch) -> None:
    def boom(text, track="classical"):
        raise RuntimeError("bad regex")

    monkeypatch.setattr(predict, "triage", boom)
    out = tmp_path / "pred.csv"
    assert predict_file(str(_write(tmp_path)), str(out)) == 8
    rows = read_csv_rows(out)
    assert rows[0]["department"] == "Other"
    assert rows[1]["urgency"] == "High"  # safety net still applies


def test_label_config_maps_and_renames(tmp_path: Path, monkeypatch) -> None:
    cfg = {"department_map": {"Roads": "BBMP-Roads"}, "urgency_map": {"High": "P1"},
           "output_columns": ["post_id", "department", "urgency"],
           "column_renames": {"post_id": "id"}}
    monkeypatch.setattr(predict, "load_label_config", lambda: cfg)
    out = tmp_path / "pred.csv"
    predict_file(str(_write(tmp_path)), str(out))
    rows = read_csv_rows(out)
    assert list(rows[0].keys()) == ["id", "department", "urgency"]
    assert rows[0]["department"] == "BBMP-Roads"          # Silk Board pothole
    assert rows[1]["urgency"] == "P1"                     # live wire -> High -> P1
