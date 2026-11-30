"""FastAPI backend for PS2 Code-Mixed Civic Complaint Triage."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

os.environ.setdefault("REPLY", "1")

from src.classify.classical import department_confidence
from src.config import DATA_DIR, DEPARTMENTS, EVAL_DIR, SPLITS_DIR, URGENCY_LEVELS
from src.dedupe import TUNED_THRESHOLDS
from src.dedupe import classical as cls_dedupe
from src.dedupe import transformer as trn_dedupe
from src.explainability import explain
from src.extract.location_resolver import load_gazetteer, resolve_location
from src.io_utils import read_csv_rows
from src.pipeline import triage
from src.priority import DEPARTMENT_PRIORITY_HIERARCHY, build_priority_hierarchy, compute_priority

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
            p = triage(r["text_raw"], track="classical", post_id=r["post_id"])
            try:
                dept_score = round(float(department_confidence(r["text_raw"])), 4)
            except Exception:
                dept_score = None
            prio = compute_priority(r["text_raw"], p["department"], p["urgency"])
            loc_res = resolve_location(p["text_clean"], p["location"], p["text_raw"])
            resolved_loc = loc_res["location"] or p["location"]
            dept_low = dept_score is not None and dept_score < 0.5
            needs_admin = bool(dept_low or loc_res["needs_admin"])
            reasons: list[str] = []
            if dept_low:
                reasons.append(f"Department model score {dept_score:.3f} < 0.50")
            if loc_res["needs_admin"]:
                reasons.append(loc_res["reason"])
            predicted.append({
                "post_id": r["post_id"], "text_raw": p["text_raw"], "text_clean": p["text_clean"],
                "department": p["department"], "urgency": p["urgency"],
                "priority": prio["priority"],
                "department_priority_rank": prio["department_priority_rank"],
                "escalated": prio["escalated"],
                "priority_reasons": prio["priority_reasons"],
                "department_model_score": dept_score,
                "dept_low_confidence": dept_low,
                "location": resolved_loc, "landmark": p["landmark"], "issue_type": p["issue_type"],
                "location_resolution": loc_res,
                "admin_review": needs_admin,
                "admin_review_reasons": reasons,
                "map_approved": not needs_admin,
                "status": p.get("status", "ok"),
                "gold_department": r["department"], "gold_urgency": r["urgency"],
                "gold_location": r.get("location", ""),
            })
        clusters = cls_dedupe.dedupe(predicted, threshold=TUNED_THRESHOLDS["classical"])
        enriched = []
        for r, cid in zip(predicted, clusters):
            loc_key = (r.get("location") or "").strip().lower()
            lat, lon = coords.get(loc_key, (None, None))   # unlocated: not plotted on the map
            can_plot = bool(lat is not None and r.get("map_approved", True))
            enriched.append({**r, "cluster_id": cid, "lat": lat, "lon": lon, "located": can_plot})
        _STATE["complaints"] = enriched
        _STATE["coords"] = coords
    return _STATE


class TriageRequest(BaseModel):
    text: str
    track: str = "classical"


class ResolveComplaintRequest(BaseModel):
    location: str
    department: str | None = None
    approve_map: bool = True


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/triage")
def post_triage(req: TriageRequest) -> dict[str, Any]:
    state = _get_state()
    result = triage(req.text, track=req.track)
    if "reply" not in result:
        from src.reply import classical as cls_reply
        from src.reply import transformer as trn_reply

        rep_mod = trn_reply if req.track == "transformer" else cls_reply
        rep = rep_mod.reply(result["text_raw"], result)
        result["reply"] = rep["reply"]
        result["reply_style"] = rep["reply_style"]
    result["explanation"] = explain(req.text, result, track=req.track)
    dept_score = result["explanation"].get("department_model_score")
    dept_low = dept_score is not None and float(dept_score) < 0.5
    loc_res = resolve_location(result["text_clean"], result.get("location", ""), result.get("text_raw", ""))
    resolved_loc = loc_res["location"] or result.get("location", "")
    needs_admin = bool(dept_low or loc_res["needs_admin"])
    reasons: list[str] = []
    if dept_low:
        reasons.append(f"Department model score {float(dept_score):.3f} < 0.50 (marked for admin review before map plotting)")
    if loc_res["needs_admin"]:
        reasons.append(loc_res["reason"])

    result["department_model_score"] = dept_score
    result["dept_low_confidence"] = dept_low
    result["location_resolution"] = loc_res
    result["resolved_location"] = resolved_loc
    result["admin_review"] = needs_admin
    result["admin_review_reasons"] = reasons

    existing: list[dict[str, Any]] = state["complaints"]

    # Not a complaint: no duplicate search, no cluster.
    if result.get("status") == "rejected":
        prio = compute_priority(req.text, result["department"], result["urgency"])
        result["priority_info"] = prio
        result["priority"] = prio["priority"]
        result["department_priority_rank"] = prio["department_priority_rank"]
        result["escalated"] = prio["escalated"]
        return {**result, "cluster_id": None, "similar_complaints": []}

    # Compute similarity against existing complaints for duplicate & consecutive-report tracking
    probe = {
        "text_raw": result["text_raw"],
        "text_clean": result["text_clean"],
        "department": result["department"],
        "location": resolved_loc,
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
    # Join an existing issue group under the same hard constraints the dedupe step uses.
    result["cluster_id"] = None
    matched_prior: list[dict[str, Any]] = []
    for score, item in sims:
        if score < 0.35:
            break
        loc_a, loc_b = (resolved_loc or "").lower(), (item["location"] or "").lower()
        if item["department"] == result["department"] and (not loc_a or not loc_b or loc_a == loc_b):
            if result["cluster_id"] is None:
                result["cluster_id"] = item["cluster_id"]
            matched_prior.append(item)

    # Also match prior unresolved records by same (location, department, issue_type)
    if resolved_loc:
        for item in existing:
            if item not in matched_prior and (
                (item.get("location") or "").lower() == resolved_loc.lower()
                and item.get("department") == result["department"]
                and (not result.get("issue_type") or item.get("issue_type") == result.get("issue_type"))
            ):
                matched_prior.append(item)

    # System-computed Rule 2 signals from historical complaint records (no user input)
    urg_rank = {"Low": 1, "Medium": 2, "High": 3}
    unresolved_prior = [m for m in matched_prior if not m.get("resolved", False)]
    has_unresolved = len(unresolved_prior) > 0
    max_age_days = max((int(m.get("age_days", 0)) for m in unresolved_prior), default=0)
    consecutive_count = len(unresolved_prior) + 1
    new_urg_val = urg_rank.get(result["urgency"], 1)
    prior_max_urg = max((urg_rank.get(str(m.get("urgency", "Low")), 1) for m in unresolved_prior), default=1)
    severity_increased = has_unresolved and (new_urg_val > prior_max_urg or consecutive_count >= 2)

    prio = compute_priority(
        req.text,
        result["department"],
        result["urgency"],
        age_days=max_age_days,
        unresolved=has_unresolved,
        consecutive_report=consecutive_count >= 2,
        severity_increased=severity_increased,
    )
    if severity_increased and not prio["priority_reasons"]:
        prio["priority_reasons"].append(
            f"Consecutive report #{consecutive_count} on unresolved issue — severity flagged automatically"
        )
    result["priority_info"] = prio
    result["priority"] = prio["priority"]
    result["department_priority_rank"] = prio["department_priority_rank"]
    result["escalated"] = prio["escalated"]
    result["consecutive_reports"] = consecutive_count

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
    loc_key = (result.get("resolved_location") or result.get("location") or "").strip().lower()
    lat, lon = state["coords"].get(loc_key, (None, None))
    map_approved = not bool(result.get("admin_review", False))
    prio = result.get("priority_info", {})
    rows.insert(0, {   # newest first, so it also tops the table under the map
        "post_id": post_id, "text_raw": result["text_raw"], "text_clean": result["text_clean"],
        "department": result["department"], "urgency": result["urgency"],
        "priority": prio.get("priority", result["urgency"]),
        "department_priority_rank": prio.get("department_priority_rank", 8),
        "escalated": bool(prio.get("escalated", False)),
        "priority_reasons": prio.get("priority_reasons", []),
        "department_model_score": result.get("department_model_score"),
        "dept_low_confidence": bool(result.get("dept_low_confidence", False)),
        "location": result.get("resolved_location") or result.get("location", ""),
        "landmark": result["landmark"], "issue_type": result["issue_type"],
        "location_resolution": result.get("location_resolution", {}),
        "admin_review": bool(result.get("admin_review", False)),
        "admin_review_reasons": result.get("admin_review_reasons", []),
        "map_approved": map_approved,
        "status": result.get("status", "ok"), "gold_department": "", "gold_urgency": "", "gold_location": "",
        "cluster_id": int(cid), "lat": lat, "lon": lon,
        "located": bool(lat is not None and map_approved), "live": True,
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


@app.get("/gazetteer")
def get_gazetteer() -> list[dict[str, Any]]:
    """Return all gazetteer localities dynamically (no hardcoded frontend lists)."""
    return load_gazetteer()


@app.get("/departments")
def get_departments() -> dict[str, Any]:
    """Return departments, urgency levels, and Rule 1 priority hierarchy."""
    return {
        "departments": DEPARTMENTS,
        "urgency_levels": URGENCY_LEVELS,
        "priority_hierarchy": DEPARTMENT_PRIORITY_HIERARCHY,
    }


@app.get("/priority-hierarchy")
def get_priority_hierarchy(
    department: str | None = Query(default=None),
    urgency: str | None = Query(default=None),
) -> dict[str, Any]:
    """Return Rule 1 & Rule 2 priority hierarchy grouped by complaint type."""
    rows = get_complaints(department=department, urgency=urgency)
    return build_priority_hierarchy(rows)


@app.get("/admin-review")
def get_admin_review() -> list[dict[str, Any]]:
    """Return complaints flagged for admin review (model score < 0.5 or unresolved location)."""
    rows = _get_state()["complaints"]
    return [r for r in rows if r.get("admin_review") and not r.get("map_approved")]


@app.post("/complaints/{post_id}/resolve")
def resolve_complaint(post_id: str, req: ResolveComplaintRequest) -> dict[str, Any]:
    """Admin confirmation: set locality (and optional department) and approve for map plotting."""
    state = _get_state()
    rows: list[dict[str, Any]] = state["complaints"]
    target = next((r for r in rows if r["post_id"] == post_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Complaint {post_id} not found")

    loc = req.location.strip()
    lat, lon = state["coords"].get(loc.lower(), (None, None))
    if loc and lat is None:
        raise HTTPException(status_code=400, detail=f"Unknown gazetteer locality: {loc}")

    if loc:
        target["location"] = loc
        target["lat"] = lat
        target["lon"] = lon
    if req.department and req.department in DEPARTMENTS:
        target["department"] = req.department
        prio = compute_priority(target["text_raw"], target["department"], target["urgency"])
        target["priority"] = prio["priority"]
        target["department_priority_rank"] = prio["department_priority_rank"]
        target["escalated"] = prio["escalated"]
    target["map_approved"] = bool(req.approve_map)
    target["admin_review"] = not bool(req.approve_map)
    target["located"] = bool(target.get("lat") is not None and target["map_approved"])
    return target
