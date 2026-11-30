"""FastAPI backend for PS2 Code-Mixed Civic Complaint Triage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import DATA_DIR, EVAL_DIR, SPLITS_DIR
from src.dedupe import TUNED_THRESHOLDS
from src.dedupe import classical as cls_dedupe
from src.dedupe import transformer as trn_dedupe
from src.io_utils import read_csv_rows
from src.pipeline import triage
from src.explainability import explain

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="PS2 Civic Complaint Triage", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_STATE: dict[str, Any] = {}


def _load_gazetteer_coords() -> dict[str, tuple[float, float]]:
    coords: dict[str, tuple[float, float]] = {}
    for r in read_csv_rows(DATA_DIR / "gazetteer.csv"):
        coords[r["locality"].strip().lower()] = (float(r["lat"]), float(r["lon"]))
    return coords


def _get_state() -> dict[str, Any]:
    if "complaints" not in _STATE:
        coords = _load_gazetteer_coords()
        rows = read_csv_rows(SPLITS_DIR / "test.csv")
        # The dashboard shows what the MODEL predicts (classical track), not the gold labels.
        # Gold labels are kept as gold_* for comparison.
        predicted = []
        for r in rows:
            p = triage(r["text_raw"], track="classical")
            predicted.append({
                "post_id": r["post_id"], "text_raw": p["text_raw"], "text_clean": p["text_clean"],
                "department": p["department"], "urgency": p["urgency"],
                "location": p["location"], "landmark": p["landmark"], "issue_type": p["issue_type"],
                "status": p.get("status", "ok"),
                "gold_department": r["department"], "gold_urgency": r["urgency"],
                "gold_location": r.get("location", ""),
            })
        clusters = cls_dedupe.dedupe(predicted, threshold=TUNED_THRESHOLDS["classical"])
        enriched = []
        for r, cid in zip(predicted, clusters):
            loc_key = (r.get("location") or "").strip().lower()
            lat, lon = coords.get(loc_key, (None, None))   # unlocated: not plotted on the map
            enriched.append({**r, "cluster_id": cid, "lat": lat, "lon": lon, "located": lat is not None})
        _STATE["complaints"] = enriched
        _STATE["coords"] = coords
    return _STATE


class TriageRequest(BaseModel):
    text: str
    track: str = "classical"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/triage")
def post_triage(req: TriageRequest) -> dict[str, Any]:
    state = _get_state()
    result = triage(req.text, track=req.track)
    result["explanation"] = explain(req.text, result, track=req.track)
    existing: list[dict[str, Any]] = state["complaints"]

    # Not a complaint: no duplicate search, no cluster.
    if result.get("status") == "rejected":
        return {**result, "cluster_id": None, "similar_complaints": []}

    # Compute similarity against existing test complaints for duplicate lookup
    probe = {
        "text_raw": result["text_raw"],
        "text_clean": result["text_clean"],
        "department": result["department"],
        "location": result["location"],
        "issue_type": result["issue_type"],
    }
    subset = existing[:80]
    if req.track == "transformer":
        sim_mat = trn_dedupe.compute_similarity_matrix([probe] + subset)
    else:
        sim_mat = cls_dedupe.compute_similarity_matrix([probe] + subset)

    sims = [(float(sim_mat[0, i + 1]), subset[i]) for i in range(len(subset))]
    sims.sort(key=lambda x: x[0], reverse=True)

    similar = [
        {
            "post_id": item["post_id"],
            "text_raw": item["text_raw"],
            "department": item["department"],
            "urgency": item["urgency"],
            "location": item["location"],
            "similarity": round(score, 3),
        }
        for score, item in sims[:5]
        if score >= 0.35
    ]
    # triage() fills cluster_id with a placeholder 0. Join an existing issue group only under the same hard
    # constraints the dedupe step uses: same department, and no two different known locations.
    result["cluster_id"] = None
    for score, item in sims:
        if score < 0.35:
            break
        loc_a, loc_b = (result["location"] or "").lower(), (item["location"] or "").lower()
        if item["department"] == result["department"] and (not loc_a or not loc_b or loc_a == loc_b):
            result["cluster_id"] = item["cluster_id"]
            break

    live_id = _add_live_complaint(state, result)
    return {**result, "similar_complaints": similar, "live_post_id": live_id}


def _add_live_complaint(state: dict[str, Any], result: dict[str, Any]) -> str | None:
    """Store a routed post so the Map tab shows it (in memory only; cleared when the server restarts).

    Posts the pipeline set aside as not civic or as discussion are not added: the map is a complaint worklist.
    A post joins the issue group of its closest similar complaint, otherwise it starts a new group.
    """
    if result.get("civic_relevant") is False or result.get("civic_discussion"):
        return None
    rows: list[dict[str, Any]] = state["complaints"]
    state["live_count"] = state.get("live_count", 0) + 1
    post_id = f"LIVE-{state['live_count']:03d}"
    cid = result.get("cluster_id")
    if cid is None:
        cid = max((int(r["cluster_id"]) for r in rows), default=-1) + 1
        result["cluster_id"] = cid
    loc_key = (result.get("location") or "").strip().lower()
    lat, lon = state["coords"].get(loc_key, (None, None))
    rows.insert(0, {   # newest first, so it also tops the table under the map
        "post_id": post_id, "text_raw": result["text_raw"], "text_clean": result["text_clean"],
        "department": result["department"], "urgency": result["urgency"],
        "location": result["location"], "landmark": result["landmark"], "issue_type": result["issue_type"],
        "status": result.get("status", "ok"), "gold_department": "", "gold_urgency": "", "gold_location": "",
        "cluster_id": int(cid), "lat": lat, "lon": lon, "located": lat is not None, "live": True,
    })
    return post_id


@app.get("/complaints")
def get_complaints(
    department: str | None = Query(default=None),
    urgency: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    rows = _get_state()["complaints"]
    out = rows
    if department:
        out = [r for r in out if r["department"].lower() == department.lower()]
    if urgency:
        out = [r for r in out if r["urgency"].lower() == urgency.lower()]
    return out


@app.get("/clusters")
def get_clusters(
    department: str | None = Query(default=None),
    urgency: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    rows = get_complaints(department=department, urgency=urgency)
    grouped: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(int(r["cluster_id"]), []).append(r)

    urg_rank = {"High": 3, "Medium": 2, "Low": 1}
    clusters: list[dict[str, Any]] = []
    for cid, items in grouped.items():
        rep = max(items, key=lambda x: urg_rank.get(x["urgency"], 0))
        geo = next((x for x in items if x.get("located")), rep)
        clusters.append(
            {
                "cluster_id": cid,
                "count": len(items),
                "location": geo["location"] or "Unknown location",
                "lat": geo["lat"],
                "lon": geo["lon"],
                "located": bool(geo.get("located")),
                "department": rep["department"],
                "urgency": rep["urgency"],
                "issue_type": rep["issue_type"],
                "sample_text": rep["text_raw"],
                "live": any(x.get("live") for x in items),
            }
        )
    clusters.sort(key=lambda c: (urg_rank.get(c["urgency"], 0), c["count"]), reverse=True)
    return clusters


@app.get("/results")
def get_results() -> list[dict[str, str]]:
    # Real-post results first (the honest estimate), then the synthetic-split table.
    rows: list[dict[str, str]] = []
    for name in ("results_real.csv", "results_real_llm.csv", "results.csv"):
        path = EVAL_DIR / name
        if path.exists():
            rows += read_csv_rows(path)
    return rows

@app.get("/hotspots")
def get_hotspots(
    department: str | None = Query(default=None),
    urgency: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    """Aggregate model-predicted complaints by gazetteer locality.

    Counts are report counts from the dashboard's held-out test sample, not population rates.
    """
    rows = get_complaints(department=department, urgency=urgency)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        locality = (row.get("location") or "").strip()
        if locality:
            grouped.setdefault(locality, []).append(row)
    urg_rank = {"High": 3, "Medium": 2, "Low": 1}
    output = []
    for locality, items in grouped.items():
        dept_counts: dict[str, int] = {}
        issue_counts: dict[str, int] = {}
        for item in items:
            dept = item.get("department") or "Other"
            issue = item.get("issue_type") or "Unspecified"
            dept_counts[dept] = dept_counts.get(dept, 0) + 1
            issue_counts[issue] = issue_counts.get(issue, 0) + 1
        coords = _get_state()["coords"].get(locality.lower(), (None, None))
        output.append({
            "location": locality, "complaint_count": len(items),
            "high_count": sum(1 for x in items if x.get("urgency") == "High"),
            "medium_count": sum(1 for x in items if x.get("urgency") == "Medium"),
            "low_count": sum(1 for x in items if x.get("urgency") == "Low"),
            "top_department": max(dept_counts, key=dept_counts.get),
            "top_issue": max(issue_counts, key=issue_counts.get),
            "lat": coords[0], "lon": coords[1],
        })
    return sorted(output, key=lambda x: (x["high_count"], x["complaint_count"]), reverse=True)
