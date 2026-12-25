"""A stand-in for the model that follows simple rules and costs nothing.

It is for tests and for running the site locally without an API key. It takes the scans at
face value, so its reports are not good enough to publish.
"""

from __future__ import annotations

import re
from typing import Any

from . import findings, scans
from .catalog import HARD_PROBLEMS, SETTING_BY_KEY
from .findings import ArtifactItem, ProblemItem, SettingItem
from .model import Job, Reading, Ruling, Rulings
from .state import Usage

_VAGUE = re.compile(r"\b(tuned|standard|suitable|appropriate|not reported|usual)\b", re.I)


class OfflineModel:
    name = "offline-rules"

    def ask(self, job: Job, system: str, text: str, answer: type, usage: Usage, context: Any = None):
        usage.calls += 1
        if job == "verify":
            return Rulings(rulings=[Ruling(number=n, holds=True, reason="", what=p.what, open_question="")
                                    for n, p in enumerate(context[2], start=1)])
        paper, state = context
        return self._read(paper, state)

    @staticmethod
    def _read(paper, state) -> Reading:
        from .audit import _to_decide

        settings, kinds = _to_decide(state, paper)
        decided = []
        for key in settings:
            hit = scans.setting_hits(paper, key)[0]
            usable = re.search(r"\d", hit.text) if SETTING_BY_KEY[key].needs_value else not _VAGUE.search(hit.text)
            decided.append(SettingItem(name=key, status="stated" if usable else "vague",
                                       value=hit.text[:80] if usable else "", evidence=[hit.id]))
        working = [r for r in state.tools if r.tool == "inspect_repo" and r.ok and r.result.get("exists", True)
                   and not r.result.get("looks_like_placeholder")]
        dead = [r for r in state.tools if r.tool == "inspect_repo" and r.ok and r not in working]
        artifacts = []
        for kind in kinds:
            cited = [s.id for s in scans.availability_sentences(paper).get(kind, [])[:1]]
            status, refs = ("released", [working[0].ref]) if working else \
                ("claimed_broken", [dead[0].ref]) if dead else \
                ("could_not_check", [state.tools[0].ref]) if findings.links_to_check(paper) else \
                ("released", []) if kind == "dataset" else ("promised_only", []) if cited else ("not_mentioned", [])
            artifacts.append(ArtifactItem(kind=kind, status=status, note="", evidence=cited + refs))
        problems = [ProblemItem(category=key, severity="high" if key in HARD_PROBLEMS else "medium",
                                what="A rule-based scan found this.", evidence=re.findall(r"\b[st]\d+\b", note))
                    for key, note in {**findings.hard_flags(state, paper), **{
                        key: f"see {scans.flagged_sentences(paper)[key][0].id}"
                        for key in ("test_set_tuning",) if scans.flagged_sentences(paper)[key]}}.items()]
        if not scans.has_spread(paper):
            problems.append(ProblemItem(category="no_variance", severity="medium", evidence=[],
                                        what="The paper reports no spread or repeat runs."))
        return Reading(is_ml_experiment_paper=True, settings=decided, artifacts=artifacts, problems=problems,
                       dismissed_flags=[], summary="This report was made in demo mode, without a language model.")
