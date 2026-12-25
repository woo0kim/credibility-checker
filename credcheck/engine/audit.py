"""One check of one paper, always in the same order. The model never picks the next step.

1. Scan the text for settings, headline numbers, availability statements and hidden text.
2. Check the paper's own links and repository, and look up its publication record.
3. One model call reads the paper with those results.
4. Code checks each finding. Rejected ones go back once, without the paper.
5. If a claim is about to be called failed on a judgment, a second model has to agree.
6. Code works out the verdict.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from . import findings, scans
from .catalog import ARTIFACTS, CORE_SETTINGS, HARD_PROBLEMS, SETTING_BY_KEY, SETTINGS
from .model import READER, REPAIR, VERIFIER, Model, ModelError, Reading, Rulings
from .findings import ProblemItem
from .outside import Outside
from .paper import Paper
from .state import ArtifactFinding, AuditState, Problem, Rejected, SettingFinding, ToolRecord, Usage

MAX_PAPER_CHARS = 180_000  # keeps the reader's prompt under the 100k tokens where its price goes up
MAX_CONFIGS = 3
Stage = Callable[[str], None]


def run(paper: Paper, outside: Outside, model: Model, stage: Stage = lambda _: None,
        usage: Usage | None = None) -> AuditState:
    """Pass usage to know what was spent even if this raises."""
    state = AuditState(model=model.name, paper_id=paper.paper_id, title=paper.title,
                       coverage=paper.coverage, links=paper.links)
    if usage is not None:
        state.usage = usage
    if paper.coverage != "full":
        state.status = "done"
        return state
    try:
        stage("sources")
        _research(state, paper, outside)
        stage("reading")
        _read(state, paper, model)
        if not state.out_of_scope:
            stage("verifying")
            _verify(state, paper, model)
        state.status = "done"
    except ModelError as error:
        state.status, state.stop_reason = "error", str(error)
        state.problems = [p for p in state.problems if p.category not in HARD_PROBLEMS]  # never confirmed
        return state
    if not state.out_of_scope:
        findings.settle_facts(state, paper)
        findings.note_unresolved_flags(state, paper)
        _note_unchecked(state, paper)
    return state


# Steps 1 and 2

def _record(state: AuditState, tool: str, args: dict, call: Callable[[], dict]) -> ToolRecord:
    result = call()
    record = ToolRecord(ref=f"t{len(state.tools) + 1}", tool=tool, args=args,
                        ok=bool(result.get("ok", True)), result=result)
    state.tools.append(record)
    return record


def _with_retry(state: AuditState, tool: str, args: dict, call: Callable[[], dict]) -> ToolRecord:
    record = _record(state, tool, args, call)
    if not record.ok and record.result.get("retryable"):
        record = _record(state, tool, args, call)
    return record


def _research(state: AuditState, paper: Paper, outside: Outside) -> None:
    for key in scans.scan_settings(paper)["no_mention"]:
        state.settings[key] = SettingFinding(key=key, status="missing", decided_by="scan")
    for url in findings.links_to_check(paper):
        repo = _with_retry(state, "inspect_repo", {"url": url}, lambda: outside.inspect_repo(url))
        if repo.ok and repo.result.get("config_files"):
            _read_configs(state, paper, outside, repo)
    if "code" not in scans.availability_sentences(paper) and not findings.links_to_check(paper):
        state.artifacts["code"] = ArtifactFinding(
            kind="code", status="not_mentioned", decided_by="scan",
            note="The paper gives no code link or availability statement.")
    # The arXiv id is exact and catches a journal version with another title. The title search
    # is the expensive kind of OpenAlex request, so it only runs when the id finds nothing.
    arxiv_id = findings.arxiv_id_of(paper)
    queries = ([arxiv_id] if arxiv_id else []) + [paper.title]
    for query in queries:
        record = _with_retry(state, "lookup_paper", {"query": query}, lambda: outside.lookup_paper(query))
        if record.ok and record.result.get("matches"):
            break
    findings.record_repo_facts(state, paper)


def _read_configs(state: AuditState, paper: Paper, outside: Outside, repo: ToolRecord) -> None:
    """Compare config files with the paper. A repository often has one config per experiment, so a
    value only counts as different when every config was read and none of them matches the paper."""
    url, branch = repo.result["url"], repo.result.get("branch", "main")
    files = sorted(repo.result["config_files"],
                   key=lambda path: not re.search(r"base|default|train|main|config", path, re.I))
    chosen, read, agreeing = files[:MAX_CONFIGS], [], set()
    for path in chosen:
        record = _record(state, "read_repo_file", {"url": url, "path": path},
                         lambda: outside.read_repo_file(url, path, branch))
        if record.ok:
            read.append(record)
            agreeing |= scans.settings_agreeing(paper, record.result.get("text", ""))
    complete = len(files) == len(read)
    for record in read:
        text = record.result.pop("text", "")
        record.result["differs_from_paper"] = [
            d for d in scans.compare_config(paper, text) if complete and d["setting"] not in agreeing]
        record.result["fills_missing"] = scans.config_fills(paper, text)
        findings.note_repo_values(state, paper, record)


# Step 3

def _to_decide(state: AuditState, paper: Paper) -> tuple[list[str], list[str]]:
    settings = [s.key for s in SETTINGS if s.key not in state.settings]
    kinds = [kind for kind in ARTIFACTS if kind not in state.artifacts
             and (kind == "code" or kind in scans.availability_sentences(paper))]
    return settings, kinds


def _ids(sentences: list, limit: int = 4) -> str:
    return ", ".join(s.id for s in sentences[:limit]) or "none"


def paper_text(state: AuditState, paper: Paper) -> str:
    lines, used, section, cut = [], 0, None, 0
    hits = {s.id for setting in SETTINGS for s in scans.setting_hits(paper, setting.key)[:3]}
    shown = [s for s in paper.sentences if s.hidden or not re.fullmatch(r"references|bibliography", s.section, re.I)]
    for sentence in shown:
        if used > MAX_PAPER_CHARS and sentence.id not in hits:
            cut += 1
            continue
        if sentence.section != section:
            section = sentence.section
            lines.append(f"## {section}")
        lines.append(f"{sentence.id} {'[invisible in the PDF] ' if sentence.hidden else ''}{sentence.text}")
        used += len(sentence.text)
    if cut:
        state.unchecked.append(f"The paper is very long, so {cut} sentences near the end were only searched "
                               "for keywords and not read in full.")
    return "\n".join(lines)


def _tool_summary(state: AuditState) -> str:
    lines = []
    for record in state.tools:
        text = findings.describe_tool_result(record)
        if record.tool == "inspect_repo" and record.ok and record.result.get("exists"):
            text += f"; placeholder: {record.result.get('looks_like_placeholder')}"
        lines.append(f"{record.ref} {record.tool}: {' '.join(text.split())[:500]}")
    return "\n".join(lines) or "none"


def _brief(state: AuditState, paper: Paper) -> str:
    settings, kinds = _to_decide(state, paper)
    available = scans.availability_sentences(paper)
    flags = _flags(state, paper)
    parts = [f"Title: {paper.title}", "", "Paper:", paper_text(state, paper), "", "Tool results:", _tool_summary(state),
             "", "Settings to decide:",
             *(f"{key} (see {_ids(scans.setting_hits(paper, key))})" for key in settings),
             "", "Artifacts to decide:", *(f"{kind} (see {_ids(available.get(kind, []))})" for kind in kinds),
             "", "Flags to settle:", *([f"{key}: {note}" for key, note in flags.items()] or ["none"]),
             "", "The paper reports spread or repeat runs somewhere: " + ("yes" if scans.has_spread(paper) else "no")]
    return "\n".join(parts)


def _flags(state: AuditState, paper: Paper) -> dict[str, str]:
    flags = findings.hard_flags(state, paper)
    flagged = scans.flagged_sentences(paper)
    for key, note in (("test_set_tuning", "the test set may have been used for tuning"),
                      ("selective_reporting", "only a best or single run may be reported")):
        if flagged[key]:
            flags[key] = f"{note} ({_ids(flagged[key], 3)})"
    return flags


Failed = list[tuple[Any, str]]


def _read(state: AuditState, paper: Paper, model: Model) -> None:
    text = _brief(state, paper)
    reading = model.ask("read", READER, text, Reading, state.usage, (paper, state))
    if not reading.is_ml_experiment_paper:
        state.out_of_scope = True
        return
    state.summary = reading.summary.strip()
    failed = _apply(reading, paper, state)
    unsettled = _unsettled(reading, paper, state)
    settings, kinds = _to_decide(state, paper)
    # A rejected minor concern is just dropped. It isn't worth another call.
    failed = [(item, reason) for item, reason in failed
              if not isinstance(item, ProblemItem) or item.category in HARD_PROBLEMS]
    if failed or unsettled or settings or kinds:
        failed_names = {_name(item) for item, _ in failed}
        left_out = [key for key in settings + kinds if key not in failed_names]
        fixed = model.ask("repair", REPAIR, _repair_text(state, paper, failed, left_out, unsettled),
                          Reading, state.usage, (paper, state))
        failed = _apply(fixed, paper, state)
        still = _unsettled(reading, paper, state)
        for category in still:
            if not any(d.category == category for d in fixed.dismissed_flags):
                state.hard_attempts[category] = state.hard_attempts.get(category, 0) + 1
    # A fix that worked settles the earlier rejection of the same kind of problem.
    for category in {p.category for p in state.problems}:
        state.hard_attempts.pop(category, None)
    settings, kinds = _to_decide(state, paper)
    state.open_items = [key for key in settings if key in CORE_SETTINGS] + kinds
    state.unchecked.extend(f"{SETTING_BY_KEY[key].label}: no decision could be backed up with the paper's text."
                           for key in settings if key not in CORE_SETTINGS)


def _name(item: Any) -> str:
    return getattr(item, "name", None) or getattr(item, "kind", None) or item.category


def _apply(reading: Reading, paper: Paper, state: AuditState) -> Failed:
    settings, kinds = _to_decide(state, paper)
    failed: Failed = []
    groups = [([i for i in reading.settings if i.name in settings],
               findings.fill_setting, findings.check_setting, findings.add_setting),
              ([i for i in reading.artifacts if i.kind in kinds],
               findings.fill_artifact, findings.check_artifact, findings.add_artifact),
              (reading.problems[:8], findings.fill_problem, findings.check_problem, findings.add_problem)]
    for items, fill, check, add in groups:
        for item in items:
            filled = fill(item, paper, state)
            reason = check(filled, paper, state)
            if not reason:
                add(filled, paper, state)
                continue
            failed.append((item, reason))
            state.rejected.append(Rejected(what=_name(item), reason=reason))
            if _name(item) in HARD_PROBLEMS:
                state.hard_attempts[_name(item)] = state.hard_attempts.get(_name(item), 0) + 1
    return failed


def _unsettled(reading: Reading, paper: Paper, state: AuditState) -> list[str]:
    """Serious flags from the scans that the model neither recorded nor dismissed."""
    settled = {p.category for p in state.problems} | {d.category for d in reading.dismissed_flags}
    return [category for category in findings.hard_flags(state, paper) if category not in settled]


def _repair_text(state: AuditState, paper: Paper, failed: Failed, left_out: list[str], unsettled: list[str]) -> str:
    wanted: list[str] = []
    for item, _ in failed:
        wanted.extend(ref for ref in item.evidence if ref.startswith("s"))
        if _name(item) in SETTING_BY_KEY:
            wanted.extend(s.id for s in scans.setting_hits(paper, _name(item))[:5])
    available, flagged = scans.availability_sentences(paper), scans.flagged_sentences(paper)
    for name in [_name(item) for item, _ in failed] + left_out + unsettled:
        if name in SETTING_BY_KEY and name in left_out:
            wanted.extend(s.id for s in scans.setting_hits(paper, name)[:5])
        wanted.extend(s.id for s in (available.get(name, []) + flagged.get(name, []))[:4])
    sentences = [paper.by_id(ref) for ref in dict.fromkeys(wanted)]
    flags = findings.hard_flags(state, paper)
    return "\n".join([
        "Rejected findings:",
        *([f"{item.model_dump_json()}\n  Reason: {reason}" for item, reason in failed] or ["none"]),
        "", "Left out, still to decide: " + (", ".join(left_out) or "none"),
        "", "Flags neither recorded nor dismissed:", *([f"{k}: {flags[k]}" for k in unsettled] or ["none"]),
        "", "Sentences:", *(f"{s.id} ({s.section}) {s.text}" for s in sentences if s),
        "", "Tool results:", _tool_summary(state)])


# Step 5

# Only a retraction found by the paper's own id or title needs no second opinion. Even a link
# that is certainly dead may turn out to be somebody else's.
def _verify(state: AuditState, paper: Paper, model: Model) -> None:
    findings.settle_facts(state, paper)
    accused = [p for p in state.problems if p.category in HARD_PROBLEMS and not _proven(p, state, paper)]
    if not accused:
        return
    text = "\n\n".join(f"Accusation {number}: {p.category}. {HARD_PROBLEMS[p.category]}\n"
                       f"First reader: {p.what}\n{_excerpts(p, paper)}"
                       for number, p in enumerate(accused, start=1))
    try:
        rulings = {r.number: r for r in model.ask("verify", VERIFIER, f"Paper: {paper.title}\n\n{text}", Rulings,
                                                  state.usage, (paper, state, accused)).rulings}
    except ModelError:
        rulings = {}
    for number, problem in enumerate(accused, start=1):
        ruling = rulings.get(number)
        if ruling and ruling.holds:
            problem.what = ruling.what.strip() or problem.what
            problem.open_question = ruling.open_question.strip() or problem.open_question
            continue
        state.problems.remove(problem)
        if ruling:
            state.dismissed.append(problem.model_copy(update={"open_question": ruling.reason}))
            if problem.category == "release_claim_false":
                for finding in state.artifacts.values():
                    if finding.status == "claimed_broken":
                        finding.status, finding.note = "not_mentioned", ruling.reason
        else:  # nobody confirmed it, so it's neither an accusation nor a clean result
            state.hard_attempts[problem.category] = state.hard_attempts.get(problem.category, 0) + 1


def _proven(problem: Problem, state: AuditState, paper: Paper) -> bool:
    return problem.category == "retracted" and "retracted" in findings.hard_flags(state, paper)


def _excerpts(problem: Problem, paper: Paper) -> str:
    """The cited sentences with their neighbors, and for a number the other places that give results."""
    order = {s.id: i for i, s in enumerate(paper.sentences)}
    chosen: set[int] = set()
    lines = []
    for item in problem.claim + problem.evidence:
        if item.ref in order:
            chosen.update(range(max(0, order[item.ref] - 2), min(len(paper.sentences), order[item.ref] + 3)))
        else:
            lines.append(f"{item.ref}: {item.text[:600]}")
    if problem.category == "number_mismatch" and problem.claim:
        words = set(re.findall(r"[a-z]{4,}", problem.claim[0].text.lower()))
        numeric = [s for s in paper.body if re.search(r"\d", s.text)]
        numeric.sort(key=lambda s: -len(words & set(re.findall(r"[a-z]{4,}", s.text.lower()))))
        chosen.update(order[s.id] for s in numeric[:25])
    for index in sorted(chosen):
        s = paper.sentences[index]
        note = " [invisible in the PDF]" if s.hidden else ""
        lines.append(f"{s.id} ({s.section}){note} {s.text[:700]}")
    return "\n".join(lines)


def _note_unchecked(state: AuditState, paper: Paper) -> None:
    for url in findings.links_to_check(paper):
        attempts, answered = findings.link_attempts(state, url)
        if attempts and not answered:
            state.unchecked.append(f"{url}: the check didn't get an answer, so nothing is known about it.")
    lookups = [record for record in state.tools if record.tool == "lookup_paper"]
    if lookups and not any(record.ok for record in lookups):
        state.unchecked.append("Retraction status and venue: the publication record could not be reached.")
    elif not any(record.result.get("matches") for record in lookups):
        state.unchecked.append("Retraction status and venue: no publication record was found for this paper.")


def dump(state: AuditState) -> dict:
    return json.loads(state.model_dump_json())
