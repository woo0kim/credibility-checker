"""Turn a finished check into the findings a reader clicks through.

Every finding has the same three parts: what the paper claims, the evidence, and the
question that is still open.
"""

from __future__ import annotations

from pydantic import BaseModel

from .catalog import HARD_PROBLEMS, SETTING_BY_KEY, SETTINGS
from .score import Score, compute, is_retracted
from .state import AuditState, Evidence
from .verdict import CLEAN, FAILED, GAPS, UNKNOWN, decide

LABELS = {FAILED: "A claim doesn't check out", GAPS: "Important details are missing",
          CLEAN: "No problems found", UNKNOWN: "Not enough to judge"}

PROBLEM_TITLES = {
    "number_mismatch": "Headline number isn't in the results", "release_claim_false": "Promised release isn't there",
    "repo_disagrees": "Released config differs from the paper", "unsupported_claim": "Strong claim without a comparison",
    "retracted": "Paper is marked as retracted", "hidden_prompt": "Hidden instructions for AI reviewers",
    "no_variance": "No spread or repeat runs reported", "test_set_tuning": "Test set may have guided choices",
    "selective_reporting": "Possibly only the best runs reported", "weak_comparison": "Comparison may not be like for like",
    "small_sample": "Small evaluation for the conclusion", "not_peer_reviewed": "No peer-reviewed venue found",
    "other": "Other reliability concern"}

PROBLEM_QUESTIONS = {
    "number_mismatch": "Which experiment does the headline number come from?",
    "release_claim_false": "Where can the promised material be downloaded now?",
    "repo_disagrees": "Which values produced the results in the paper?",
    "unsupported_claim": "What was the method compared with, under the same conditions?",
    "retracted": "Why was the paper retracted, and do any of the results still stand?",
    "hidden_prompt": "Why is this text in the paper?",
    "no_variance": "How much do the results change between repeat runs?",
    "test_set_tuning": "What do the results look like when choices are made on separate validation data?",
    "selective_reporting": "What did the runs that aren't reported show?",
    "weak_comparison": "Were the other methods given the same data, tuning and compute?",
    "small_sample": "Does the result hold on a larger evaluation?",
    "not_peer_reviewed": "Has the paper been reviewed anywhere since?",
    "other": "What would the authors say about this?"}

SETTING_QUESTIONS = {
    "optimizer": "Which optimizer was used, with which parameters?",
    "learning_rate": "What learning rate was used?", "lr_schedule": "Did the learning rate change during training, and how?",
    "batch_size": "What batch size was used?", "training_length": "How many epochs or steps was the model trained for?",
    "random_seeds": "How many runs with different seeds are behind each number?",
    "data_split": "Which examples were used for training, validation and testing?",
    "preprocessing": "What was done to the data before training?",
    "model_architecture": "What are the exact sizes and layer counts of the model?",
    "regularization": "Which regularization was used, and how strong?",
    "hyperparameter_selection": "How were the hyperparameters chosen, and on which data?",
    "hardware": "What hardware were the experiments run on?", "software": "Which library versions were used?"}

ARTIFACT_LABELS = {"code": "Code", "weights": "Trained models", "dataset": "Dataset", "splits": "Data splits",
                   "configs": "Config files", "logs": "Training logs"}
ARTIFACT_STATUS = {"released": "available", "claimed_broken": "link is dead or empty", "promised_only": "promised for later",
                   "on_request": "only on request", "not_mentioned": "not mentioned", "could_not_check": "could not be checked"}


class Card(BaseModel):
    id: str
    group: str  # problems, details, materials or confirmed
    tone: str  # fail, warn, note or ok
    title: str
    status: str
    what: str = ""
    claim: list[Evidence] = []
    claim_note: str = ""  # shown when there is no sentence to quote
    evidence: list[Evidence] = []
    question: str = ""
    advice: str = ""


class Report(BaseModel):
    title: str
    verdict: str
    label: str
    reason: str
    summary: str
    retracted: bool
    score: Score | None
    cards: list[Card]
    unchecked: list[str]
    dismissed: int
    venue: str = ""


def _problem_cards(state: AuditState) -> list[Card]:
    order = {"high": 0, "medium": 1, "low": 2}
    cards = []
    for p in sorted(state.problems, key=lambda p: (p.category not in HARD_PROBLEMS, order[p.severity])):
        hard = p.category in HARD_PROBLEMS
        evidence = list(p.evidence)
        if p.category == "number_mismatch":
            evidence.append(Evidence(ref="scan", where="Text search", text=(
                "The number in this sentence doesn't appear in the text or tables of the other sections, "
                "also not rounded or as a percentage. Numbers inside figures can't be read.")))
        if p.category == "no_variance":
            evidence.append(Evidence(ref="scan", where="Text search", text=(
                "No standard deviation, error bars, confidence interval or repeat runs were found.")))
        cards.append(Card(
            id=f"problem-{len(cards) + 1}", group="problems", tone="fail" if hard else "warn" if p.severity != "low" else "note",
            title=PROBLEM_TITLES[p.category], status="Doesn't check out" if hard else f"{p.severity.capitalize()} concern",
            what=p.what, claim=p.claim, claim_note="This is about the paper as a whole and not one sentence.",
            evidence=evidence, question=p.open_question or PROBLEM_QUESTIONS[p.category]))
    return cards


def _setting_cards(state: AuditState) -> list[Card]:
    cards = []
    for setting in SETTINGS:
        finding = state.settings.get(setting.key)
        if finding is None:
            continue
        slug = "setting-" + setting.key.replace("_", "-")
        if finding.status == "stated":
            cards.append(Card(id=slug, group="confirmed", tone="ok", title=setting.label, status="Stated",
                              what=finding.value, claim=finding.evidence, evidence=[]))
            continue
        evidence = []
        found = state.repo_values.get(setting.key)
        if found:
            evidence.append(Evidence(ref=found.ref, where=found.path, text=f"The released config says {found.value}."))
        elif finding.status == "missing" and finding.decided_by == "scan":
            evidence.append(Evidence(ref="scan", where="Text search", text="No sentence in the paper mentions this."))
        cards.append(Card(
            id=slug, group="details", tone="note" if found or not setting.core else "warn", title=setting.label,
            status="Only in the code" if found else "Too vague to use" if finding.status == "vague" else "Not in the paper",
            what=setting.why, claim=finding.evidence, claim_note="The paper doesn't say.", evidence=evidence,
            question=SETTING_QUESTIONS[setting.key], advice="" if found else setting.start_with))
    return sorted(cards, key=lambda c: c.tone != "warn")


def _artifact_cards(state: AuditState) -> list[Card]:
    cards = []
    for kind, finding in state.artifacts.items():
        ok = finding.status == "released"
        tone = "ok" if ok else "fail" if finding.status == "claimed_broken" else "note"
        label = ARTIFACT_LABELS[kind]
        cards.append(Card(
            id=f"material-{kind}", group="materials", tone=tone, title=label, status=ARTIFACT_STATUS[finding.status].capitalize(),
            what=finding.note, claim=[e for e in finding.evidence if e.ref.startswith("s")],
            claim_note="The paper doesn't say.", evidence=[e for e in finding.evidence if not e.ref.startswith("s")],
            question="" if ok else f"Where can the {label.lower()} be found?"))
    return cards


def _venue(state: AuditState) -> str:
    for record in state.tools:
        if record.tool == "lookup_paper" and record.ok and record.result.get("matches"):
            first = record.result["matches"][0]
            return ", ".join(str(part) for part in (first.get("venue"), first.get("year")) if part)
    return ""


def build(state: AuditState) -> Report:
    verdict = decide(state)
    in_scope = state.coverage == "full" and not state.out_of_scope and state.status == "done"
    problems = _problem_cards(state)
    return Report(
        title=state.title or "Untitled paper", verdict=verdict.label,
        label="Retracted" if is_retracted(state) else LABELS[verdict.label], reason=verdict.reason,
        summary=state.summary, retracted=is_retracted(state), score=compute(state, verdict),
        cards=problems + (_setting_cards(state) + _artifact_cards(state) if in_scope else []),
        unchecked=state.unchecked, dismissed=len(state.dismissed), venue=_venue(state) if in_scope else "")
