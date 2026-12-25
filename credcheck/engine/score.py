"""The 0 to 100 score. Plain arithmetic on checked findings, shown in full on the report.

There is no score when the checks couldn't settle the paper, and none for a retracted one:
a number next to "retracted" would only be read as a second opinion about it.
"""

from __future__ import annotations

from pydantic import BaseModel

from .catalog import HARD_PROBLEMS, SETTINGS
from .state import AuditState
from .verdict import UNKNOWN, Verdict

FAILED_CLAIM_CAP = 40
_SETTING_CREDIT = {"stated": 1.0, "vague": 0.3, "missing": 0.0}
_RELEASE_CREDIT = {"released": 1.0, "on_request": 0.4, "promised_only": 0.2, "not_mentioned": 0.0, "claimed_broken": 0.0}
_SEVERITY_COST = {"high": 0.5, "medium": 0.3, "low": 0.1}


class Part(BaseModel):
    label: str
    points: int
    out_of: int
    why: str


class Score(BaseModel):
    total: int
    parts: list[Part]
    capped: bool = False


def is_retracted(state: AuditState) -> bool:
    return any(p.category == "retracted" for p in state.problems)


def compute(state: AuditState, verdict: Verdict) -> Score | None:
    if verdict.label == UNKNOWN or is_retracted(state):
        return None
    failed = {p.category for p in state.problems if p.category in HARD_PROBLEMS}
    claims = max(0.0, 1 - 0.5 * len(failed))

    earned = possible = usable = 0.0
    for setting in SETTINGS:
        weight = 2 if setting.core else 1
        finding = state.settings.get(setting.key)
        credit = _SETTING_CREDIT[finding.status] if finding else 0.0
        if setting.key in state.repo_values:
            credit = max(credit, 0.8)
        usable += credit >= 0.8
        earned, possible = earned + weight * credit, possible + weight

    code = state.artifacts.get("code")
    data = state.artifacts.get("dataset")
    openness = _RELEASE_CREDIT.get(code.status if code else "", 0.0)
    if data:  # a paper that never talks about where its data is isn't marked down for it here
        openness = 0.75 * openness + 0.25 * _RELEASE_CREDIT.get(data.status, 0.0)

    soft = [p for p in state.problems if p.category not in HARD_PROBLEMS]
    reporting = max(0.0, 1 - sum(_SEVERITY_COST[p.severity] for p in soft))

    parts = [
        Part(label="Claims hold up", points=round(40 * claims), out_of=40,
             why=f"{len(failed)} kind{'s' if len(failed) != 1 else ''} of failed claim" if failed else "No claim failed a check"),
        Part(label="Can be reproduced", points=round(30 * earned / possible), out_of=30,
             why=f"{int(usable)} of {len(SETTINGS)} settings can be found"),
        Part(label="Code and data", points=round(15 * openness), out_of=15,
             why="Code " + {"released": "is available", "on_request": "is only on request", "promised_only": "is promised for later",
                            "claimed_broken": "link is dead or empty"}.get(code.status if code else "", "isn't mentioned")),
        Part(label="Careful reporting", points=round(15 * reporting), out_of=15,
             why=f"{len(soft)} concern{'s' if len(soft) != 1 else ''}" if soft else "No concerns came up"),
    ]
    total = sum(part.points for part in parts)
    capped = bool(failed) and total > FAILED_CLAIM_CAP
    return Score(total=FAILED_CLAIM_CAP if capped else total, parts=parts, capped=capped)
