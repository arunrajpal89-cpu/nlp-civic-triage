"""Livelihood & survival priority hierarchy (Rule 1) and dynamic escalation (Rule 2)."""

from __future__ import annotations

import re
from typing import Any

# Rule 1: Department priority hierarchy based on human livelihood and survival impact
# (1 = highest priority, 8 = lowest priority).
DEPARTMENT_PRIORITY_HIERARCHY: list[dict[str, Any]] = [
    {"rank": 1, "department": "Water supply", "rationale": "Essential for drinking water, sanitation, and daily survival"},
    {"rank": 2, "department": "Drainage", "rationale": "Sewage overflow, flooding, and open manholes pose acute health/safety risks"},
    {"rank": 3, "department": "Electricity and streetlights", "rationale": "Live wires, electrocution hazards, and dark-street safety"},
    {"rank": 4, "department": "Roads", "rationale": "Deep potholes, cave-ins, and commuter accident hazards"},
    {"rank": 5, "department": "Garbage and sanitation", "rationale": "Toxic/uncollected waste and vector-borne disease risk"},
    {"rank": 6, "department": "Traffic", "rationale": "Broken signals and gridlock impeding emergency movement"},
    {"rank": 7, "department": "Parks", "rationale": "Fallen branches and public recreation safety"},
    {"rank": 8, "department": "Other", "rationale": "General civic requests and uncategorised reports"},
]

DEPT_RANK: dict[str, int] = {
    item["department"]: int(item["rank"]) for item in DEPARTMENT_PRIORITY_HIERARCHY
}

PRIORITY_LEVELS = ["Low", "Medium", "High"]

_UNRESOLVED_RE = re.compile(
    r"\b(unresolved|not\s+fixed|still\s+(?:open|broken|pending|same)|no\s+action|"
    r"repeated|again|consecutive|second\s+time|multiple\s+times|getting\s+worse|"
    r"worsening|worse|severe|escalat(?:ed|ing)|madilla|nodthilla)\b",
    re.IGNORECASE,
)
_OVER_30_DAYS_RE = re.compile(
    r"\b(?:([3-9]\d|\d{3,})\s*\+?\s*days?|(\d+)\s*\+?\s*months?|more\s+than\s+(?:a\s+month|30\s+days)|"
    r"ondu\s+tingalu|tingalu)\b",
    re.IGNORECASE,
)

# Keywords indicating a complaint is cascading into a higher-priority department.
_DEPT_CASCADE_SIGNALS: dict[str, re.Pattern[str]] = {
    "Water supply": re.compile(r"\b(no\s+water|water\s+contaminat|dirty\s+water|pipe\s+burst|neeru\s+illa|neeru\s+barthilla)\b", re.I),
    "Drainage": re.compile(r"\b(drainage|sewage|manhole|flooding|waterlogging|gutter|overflow)\b", re.I),
    "Electricity and streetlights": re.compile(r"\b(live\s+wire|electric\s+pole|sparking|electrocution|short\s+circuit|transformer)\b", re.I),
    "Roads": re.compile(r"\b(pothole|cave[\s\-]?in|road\s+collapse|gundi)\b", re.I),
    "Garbage and sanitation": re.compile(r"\b(garbage|toxic\s+waste|dead\s+animal|kasa)\b", re.I),
}


def _detect_over_30_days(text: str, age_days: int | None = None) -> bool:
    if age_days is not None and age_days > 30:
        return True
    m = _OVER_30_DAYS_RE.search(text or "")
    if not m:
        return False
    if m.group(1):
        return int(m.group(1)) > 30
    if m.group(2):
        return int(m.group(2)) >= 1
    return True


def _detect_cascading_department(text: str, current_dept: str) -> str | None:
    cur_rank = DEPT_RANK.get(current_dept, 8)
    best_dept: str | None = None
    best_rank = cur_rank
    for dept, pat in _DEPT_CASCADE_SIGNALS.items():
        r = DEPT_RANK.get(dept, 8)
        if r < best_rank and pat.search(text or ""):
            best_rank = r
            best_dept = dept
    return best_dept


def compute_priority(
    text: str,
    department: str,
    base_urgency: str,
    *,
    age_days: int | None = None,
    unresolved: bool = False,
    consecutive_report: bool = False,
    severity_increased: bool = False,
) -> dict[str, Any]:
    """Compute Rule 1 department rank and Rule 2 dynamic priority escalation."""
    dept = department if department in DEPT_RANK else "Other"
    rank = DEPT_RANK[dept]
    base = base_urgency if base_urgency in PRIORITY_LEVELS else "Low"
    base_idx = PRIORITY_LEVELS.index(base)

    is_old_or_unresolved = unresolved or _detect_over_30_days(text, age_days) or bool(_UNRESOLVED_RE.search(text or ""))
    has_followup_severity = consecutive_report or severity_increased or bool(_UNRESOLVED_RE.search(text or ""))
    cascading_to = _detect_cascading_department(text, dept)

    escalated = False
    reasons: list[str] = []
    if is_old_or_unresolved and has_followup_severity:
        escalated = True
        reasons.append("Unresolved / >30 days old with consecutive or worsening report")
    if cascading_to is not None:
        escalated = True
        reasons.append(f"Cascades into higher-priority department ({cascading_to})")

    final_idx = min(len(PRIORITY_LEVELS) - 1, base_idx + (1 if escalated else 0))
    final_priority = PRIORITY_LEVELS[final_idx]

    return {
        "department_priority_rank": rank,
        "base_urgency": base,
        "priority": final_priority,
        "escalated": escalated and final_idx > base_idx,
        "escalation_triggered": escalated,
        "cascading_to": cascading_to,
        "priority_reasons": reasons,
    }


def build_priority_hierarchy(complaints: list[dict[str, Any]]) -> dict[str, Any]:
    """Build department priority hierarchy and group issues belonging to the same complaint type."""
    by_issue: dict[str, list[dict[str, Any]]] = {}
    for c in complaints:
        issue = (c.get("issue_type") or "Unspecified").strip() or "Unspecified"
        by_issue.setdefault(issue, []).append(c)

    issue_groups: list[dict[str, Any]] = []
    for issue, items in by_issue.items():
        # Order items within the same complaint type by Rule 1 dept rank, then Rule 2 priority
        sorted_items = sorted(
            items,
            key=lambda x: (
                DEPT_RANK.get(str(x.get("department", "Other")), 8),
                -PRIORITY_LEVELS.index(str(x.get("priority", x.get("urgency", "Low"))) if str(x.get("priority", x.get("urgency", "Low"))) in PRIORITY_LEVELS else "Low"),
            ),
        )
        top_dept = sorted_items[0].get("department", "Other")
        top_rank = DEPT_RANK.get(str(top_dept), 8)
        escalated_count = sum(1 for x in items if x.get("escalated"))
        high_count = sum(1 for x in items if (x.get("priority") or x.get("urgency")) == "High")
        issue_groups.append({
            "issue_type": issue,
            "count": len(items),
            "top_department": top_dept,
            "department_priority_rank": top_rank,
            "high_count": high_count,
            "escalated_count": escalated_count,
            "items": [
                {
                    "post_id": it.get("post_id", ""),
                    "department": it.get("department", "Other"),
                    "department_priority_rank": DEPT_RANK.get(str(it.get("department", "Other")), 8),
                    "urgency": it.get("urgency", "Low"),
                    "priority": it.get("priority", it.get("urgency", "Low")),
                    "escalated": bool(it.get("escalated", False)),
                    "location": it.get("location", ""),
                    "text_raw": it.get("text_raw", ""),
                }
                for it in sorted_items[:12]
            ],
        })

    issue_groups.sort(key=lambda g: (g["department_priority_rank"], -g["high_count"], -g["count"]))

    return {
        "department_hierarchy": DEPARTMENT_PRIORITY_HIERARCHY,
        "issue_type_hierarchy": issue_groups,
    }
