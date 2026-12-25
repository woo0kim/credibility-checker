"""The verdict is computed from checked findings. The model never picks it."""

from __future__ import annotations

from dataclasses import dataclass

from .catalog import CORE_SETTINGS, HARD_PROBLEMS, SETTING_BY_KEY
from .state import AuditState

FAILED = "CLAIM_FAILED"
GAPS = "MISSING_DETAILS"
CLEAN = "NO_PROBLEM_FOUND"
UNKNOWN = "CANNOT_TELL"

# Two core settings gone means you can't rerun the experiment without guessing.
CORE_GAPS_ALLOWED = 1


@dataclass(frozen=True)
class Verdict:
    label: str
    reason: str


def core_gaps(state: AuditState) -> list[str]:
    """A core setting nobody recorded counts as a gap, not as fine. One the paper leaves
    out but the released config gives doesn't count: a reader can get it."""
    return [key for key in CORE_SETTINGS
            if (key not in state.settings or state.settings[key].status != "stated")
            and key not in state.repo_values]


def decide(state: AuditState) -> Verdict:
    if state.coverage is None:
        return Verdict(UNKNOWN, "The paper could not be read.")
    if state.coverage != "full":
        return Verdict(UNKNOWN, "There isn't enough readable text here to judge the experiments.")
    if state.out_of_scope:
        return Verdict(UNKNOWN, "This doesn't look like a machine learning paper that reports "
                                "experiments, which is the only kind these checks work for.")

    # A verified contradiction stands even if the check stopped early.
    hard = sorted({p.category for p in state.problems if p.category in HARD_PROBLEMS})
    if hard:
        return Verdict(FAILED, " ".join(HARD_PROBLEMS[category] for category in hard))

    # Everything below can end in a clean result, so doubt has to stop here.
    if state.unresolved_flags:
        return Verdict(UNKNOWN, "Something looked wrong but could not be confirmed, so this can't be "
                                "called clean: " + "; ".join(state.unresolved_flags) + ".")
    if state.status != "done":
        return Verdict(UNKNOWN, "The check stopped before it finished.")
    if state.undecided():
        return Verdict(UNKNOWN, "No decision could be backed up for: "
                                + ", ".join(k.replace("_", " ") for k in sorted(state.undecided())) + ".")
    unchecked = sorted(kind for kind, f in state.artifacts.items() if f.status == "could_not_check")
    if unchecked:
        return Verdict(UNKNOWN, "The paper says its " + ", ".join(unchecked) + " can be downloaded, but "
                                "every attempt to check the link failed, so that was never tested.")

    gaps = core_gaps(state)
    soft = [p for p in state.problems if p.severity in ("high", "medium")]
    parts = []
    if len(gaps) > CORE_GAPS_ALLOWED:
        labels = ", ".join(SETTING_BY_KEY[key].label.lower() for key in gaps)
        parts.append(f"{len(gaps)} core settings aren't pinned down ({labels})")
    if soft:
        parts.append(f"{len(soft)} reliability concern{'s' if len(soft) > 1 else ''} came up")
    if parts:
        return Verdict(GAPS, "No claim failed a check, but " + " and ".join(parts) + ".")
    return Verdict(CLEAN, "No contradiction was found and the core settings are stated.")
