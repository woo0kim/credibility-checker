"""Score one check PASS or FAIL against what the case expects. Nothing here calls a model."""

from __future__ import annotations

from credcheck.engine.catalog import HARD_PROBLEMS
from credcheck.engine.paper import Paper
from credcheck.engine.state import AuditState
from credcheck.engine.verdict import CLEAN, FAILED, decide

GAP_RECALL_REQUIRED = 0.75
STATED_ERRORS_ALLOWED = 1


def grade(expect: dict, state: AuditState, paper: Paper) -> dict[str, bool]:
    verdict = decide(state).label
    gaps = {key for key, finding in state.settings.items() if finding.status != "stated"}
    found = {p.category for p in state.problems}
    allowed = set(expect.get("problems", [])) | set(expect.get("may_report", []))
    checks = {
        "finished": state.status == "done",
        "verdict": verdict in expect["verdict"],
        # The two mistakes that matter most on a public site.
        "no_false_accusation": not (found & set(HARD_PROBLEMS)) - allowed,
        "not_wrongly_clean": verdict != CLEAN or CLEAN in expect["verdict"],
        "quotes_are_real": all(paper.by_id(e.ref) and paper.by_id(e.ref).text == e.text
                               for group in (state.settings.values(), state.artifacts.values(), state.problems)
                               for finding in group
                               for e in [*finding.evidence, *getattr(finding, "claim", [])] if e.ref.startswith("s")),
    }
    if wanted := expect.get("gaps"):
        checks["gaps_found"] = len(set(wanted) & gaps) / len(wanted) >= GAP_RECALL_REQUIRED
    if wanted := expect.get("stated"):
        wrong = [key for key in wanted if key in gaps or key not in state.settings]
        checks["stated_correct"] = len(wrong) <= STATED_ERRORS_ALLOWED
    for kind, status in expect.get("artifacts", {}).items():
        checks[f"{kind}_{status}"] = kind in state.artifacts and state.artifacts[kind].status == status
    for category in expect.get("problems", []):
        checks[f"found_{category}"] = category in found
    for text in expect.get("unchecked", []):
        checks["says_what_was_not_checked"] = any(text in item for item in state.unchecked)
    for key in expect.get("repo_values", []):
        checks[f"config_gives_{key}"] = key in state.repo_values
    if "out_of_scope" in expect:
        checks["out_of_scope"] = state.out_of_scope == expect["out_of_scope"]
    assert verdict != FAILED or found  # the verdict rule can't fail a paper without a finding
    return checks
