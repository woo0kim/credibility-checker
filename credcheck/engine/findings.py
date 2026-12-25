"""Check what the model proposes before any of it reaches the report.

The model reads and judges, and these functions decide whether its judgment is
consistent with the paper and the tool results. Each check returns None if the
finding is acceptable, or a sentence explaining the problem, which goes straight
back to the model so it can fix the finding.

This catches inconsistent findings, not wrong ones. If the model cites a real
sentence and misreads it, nothing here will notice.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from . import scans
from .catalog import (ARTIFACT_STATUS, ARTIFACTS, HARD_PROBLEMS, PROBLEM_CATEGORIES, SETTING_BY_KEY,
                      SETTINGS)
from .paper import Paper, is_repo_like
from .state import (ArtifactFinding, AuditState, Evidence, Problem, RepoValue,
                    SettingFinding, ToolRecord)

SettingName = Literal[tuple(s.key for s in SETTINGS)]  # type: ignore[valid-type]
ArtifactKind = Literal[tuple(ARTIFACTS)]  # type: ignore[valid-type]
ArtifactStatus = Literal[ARTIFACT_STATUS]  # type: ignore[valid-type]
ProblemCategory = Literal[PROBLEM_CATEGORIES]  # type: ignore[valid-type]


class SettingItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: SettingName
    status: Literal["stated", "vague", "missing"]
    value: str
    evidence: list[str]


class ArtifactItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: ArtifactKind
    status: ArtifactStatus
    note: str
    evidence: list[str]


class ProblemItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: ProblemCategory
    severity: Literal["high", "medium", "low"]
    what: str
    claim: str = ""  # id of the sentence where the paper makes the claim
    evidence: list[str]
    open_question: str = ""



def _sentence_refs(refs: list[str]) -> list[str]:
    return [ref for ref in refs if re.fullmatch(r"s\d+", ref)]


def _tool_refs(refs: list[str]) -> list[str]:
    return [ref for ref in refs if re.fullmatch(r"t\d+", ref)]


def bad_refs(refs: list[str], paper: Paper, state: AuditState) -> str | None:
    for ref in refs:
        if re.fullmatch(r"s\d+", ref):
            if paper.by_id(ref) is None:
                return f"{ref} is not a sentence in this paper. Copy ids exactly from the tool results"
        elif re.fullmatch(r"t\d+", ref):
            if state.tool_by_ref(ref) is None:
                return f"{ref} is not a tool result from this run. Copy the ref field of a tool result"
        else:
            return f"{ref!r} is not a valid id. Use ids like s12 or t3, or none if there is no evidence"
    return None


def resolve(refs: list[str], paper: Paper, state: AuditState) -> list[Evidence]:
    """Swap ids for the real text, so the report shows sources and not the model's words."""
    out: list[Evidence] = []
    for ref in refs:
        if ref.startswith("s"):
            sentence = paper.by_id(ref)
            if sentence:
                page = f", p.{sentence.page}" if sentence.page else ""
                out.append(Evidence(ref=ref, text=sentence.text, where=f"{sentence.section}{page}"))
        else:
            record = state.tool_by_ref(ref)
            if record:
                out.append(Evidence(ref=ref, text=describe_tool_result(record), where=record.tool))
    return out


def describe_tool_result(record: ToolRecord) -> str:
    result = record.result
    if not record.ok:
        return f"{record.tool} failed: {result.get('error', 'unknown error')}"
    if record.tool == "inspect_repo":
        if not result.get("exists", True):
            return f"{result.get('url')} does not exist (HTTP 404)"
        return (f"{result.get('url')}: {result.get('file_count')} files, "
                f"{result.get('code_file_count')} code files, last push {result.get('last_push')}")
    if record.tool == "check_link":
        return f"{result.get('url')} returned HTTP {result.get('status')}"
    if record.tool == "read_repo_file":
        differs = result.get("differs_from_paper") or []
        fills = result.get("fills_missing") or []
        lines = [f"{d['setting'].replace('_', ' ')} is {d['in_repo']}" for d in differs]
        lines += [str(f["line"]) for f in fills]
        return f"{result.get('path')} in {result.get('url')}: " + ("; ".join(lines) or "no training values found")
    if record.tool == "lookup_paper":
        matches = result.get("matches", [])
        if not matches:
            return f"no record found for {result.get('query')!r}"
        first = matches[0]
        return (f"{first.get('title')} ({first.get('year')}), venue: {first.get('venue') or 'none'}, "
                f"{'marked as retracted' if first.get('is_retracted') else 'not marked as retracted'}")
    return f"{record.tool} result"


def _about_this_paper(record: ToolRecord, paper: Paper) -> bool:
    """A link only counts as evidence if the paper itself gives that link.

    The model once copied the example URL from a tool description, got a 404, and
    used it as proof of a dead repository on a paper with no links at all.
    """
    url = str(record.result.get("url") or record.args.get("url") or "").rstrip("/")
    return any(url == link.rstrip("/") for link in paper.links)


def _repo_check_failed_for_real(record: ToolRecord, paper: Paper) -> bool:
    """True only for a check of the paper's own link that worked and came back negative."""
    if not record.ok or not _about_this_paper(record, paper):
        return False
    result = record.result
    return (result.get("exists") is False or result.get("reachable") is False
            or bool(result.get("looks_like_placeholder")))


def check_setting(item: SettingItem, paper: Paper, state: AuditState) -> str | None:
    setting = SETTING_BY_KEY[item.name]
    if error := bad_refs(item.evidence, paper, state):
        return error
    if item.status == "missing":
        hits = scans.setting_hits(paper, item.name)
        if hits:
            ids = ", ".join(s.id for s in hits[:3])
            return (f"the paper does mention {setting.label.lower()} in {ids}. "
                    f"Read them. If they give no usable value, mark it vague and cite them")
        return None
    cited = [paper.by_id(ref) for ref in _sentence_refs(item.evidence)]
    if not cited:
        return (f"status {item.status} needs at least one sentence id as evidence. Add the id of "
                f"the sentence that gives it, or use missing if the paper never mentions it")
    if not any(scans.mentions_setting(item.name, s.text) for s in cited if s):
        hits = ", ".join(s.id for s in scans.setting_hits(paper, item.name)[:3])
        return (f"none of the cited sentences mention {setting.label.lower()}. "
                + (f"Cite one of {hits} instead" if hits else "Use missing, since the paper never mentions it"))
    if item.status == "stated" and setting.needs_value:
        if not any(re.search(r"\d", s.text) for s in cited if s):
            return "the cited sentences contain no number, so mark this vague instead"
    return None


def check_artifact(item: ArtifactItem, paper: Paper, state: AuditState) -> str | None:
    if error := protected_artifact(item, state):
        return error
    if error := bad_refs(item.evidence, paper, state):
        return error
    sentences = _sentence_refs(item.evidence)
    tools = [state.tool_by_ref(ref) for ref in _tool_refs(item.evidence)]

    if item.status == "not_mentioned":
        statements = scans.availability_sentences(paper).get(item.kind, [])
        if statements:
            ids = ", ".join(s.id for s in statements[:3])
            return (f"the paper does talk about availability of {item.kind} in {ids}. Read them, "
                    "then use released, claimed_broken, promised_only or on_request as they say")
        return None
    if item.status == "could_not_check":
        if not any(record and not record.ok for record in tools):
            return ("could_not_check needs the id of a failed tool call. If the check worked, use "
                    "released, or claimed_broken if it showed the link is dead or empty")
        return None
    if item.status == "claimed_broken":
        if any(record and not record.ok for record in tools):
            return ("that tool call failed, which says nothing about the artifact. "
                    "Use could_not_check")
        if not links_to_check(paper):
            return ("this paper gives no link, so nothing can be broken. Use on_request or "
                    "promised_only if it says so, otherwise not_mentioned")
        if not sentences or not any(record and _repo_check_failed_for_real(record, paper) for record in tools):
            return ("claimed_broken needs both in evidence: the sentence id where the paper makes "
                    "the claim, and the tool ref showing that a link from the paper is dead or empty. "
                    "If the link works, use released. If the check failed, use could_not_check")
        return None
    if item.status == "released":
        if item.kind == "dataset" and sentences:
            return None  # naming a public dataset is enough for this one
        if not any(record and record.ok and _about_this_paper(record, paper)
                   and not _repo_check_failed_for_real(record, paper) for record in tools):
            return ("released needs a successful tool result for a link given in the paper. "
                    "If the check failed, use "
                    "could_not_check. With no link, use promised_only, on_request or not_mentioned")
        return None
    if not sentences:  # promised_only, on_request
        return f"{item.status} needs the sentence that says so. Cite it, or use not_mentioned"
    return None


def with_claim(item: ProblemItem) -> ProblemItem:
    """The checks look at every cited id together, so the claim goes first in the list."""
    if not item.claim or item.claim in item.evidence:
        return item
    return item.model_copy(update={"evidence": [item.claim, *item.evidence]})


def check_problem(item: ProblemItem, paper: Paper, state: AuditState) -> str | None:
    item = with_claim(item)
    if error := bad_refs(item.evidence, paper, state):
        return error
    if not item.what.strip():
        return "say what the problem is in one sentence in the third field"
    sentences = [paper.by_id(ref) for ref in _sentence_refs(item.evidence)]
    tools = [state.tool_by_ref(ref) for ref in _tool_refs(item.evidence)]
    tools_named = {record.tool for record in tools if record}
    category = item.category

    if category == "no_variance":
        if scans.has_spread(paper):
            return ("the paper does report spread or significance somewhere, so this doesn't hold. "
                    "Leave it out")
        return None
    if category == "number_mismatch":
        flagged = {entry["sentence"].split(":", 1)[0]
                   for entry in scans.check_headline_numbers(paper, limit=50)}
        if not flagged & set(item.evidence):
            flagged_ids = sorted(flagged, key=lambda ref: int(ref[1:]))[:3]
            return ("cite a headline sentence that scan_claims listed as not matching the results"
                    + (f": {', '.join(flagged_ids)}" if flagged_ids else ". It listed none, so leave this out"))
        return None
    if category == "release_claim_false":
        if not sentences or not any(record and _repo_check_failed_for_real(record, paper) for record in tools):
            return ("this needs both in evidence: the sentence id making the claim, and the tool "
                    "ref of a working check showing that a link from the paper is dead or empty. "
                    "If the check failed, this isn't a problem: record the artifact as could_not_check")
        return None
    if category == "repo_disagrees":
        if not sentences or "read_repo_file" not in tools_named:
            return ("cite the paper's sentence and the read_repo_file result that disagrees with it, "
                    "or leave it out")
        return None
    if category == "unsupported_claim":
        if not any(s and scans.is_strong_claim(s.text) for s in sentences):
            strong = ", ".join(s.id for s in scans.flagged_sentences(paper)["unsupported_claim"][:3])
            return ("cite the strong claim itself, from scan_claims"
                    + (f": {strong}" if strong else ". It listed none, so leave this out"))
        if scans.has_comparison(paper):
            return ("the paper does compare against other methods, so this isn't unsupported. "
                    "Use weak_comparison if the comparison looks unfair")
        return None
    if category == "retracted":
        for record in tools:
            if record and record.tool == "lookup_paper" and any(
                    match.get("is_retracted") for match in record.result.get("matches", [])):
                return None
        return ("cite the lookup_paper result that shows the retraction. If no result shows one, "
                "leave this out")
    if category == "hidden_prompt":
        flagged = {s.id for s in scans.hidden_prompt_sentences(paper)}
        if not flagged & set(item.evidence):
            flagged_ids = ", ".join(s.id for s in scans.hidden_prompt_sentences(paper)[:3])
            return ("cite the sentence scan_claims listed under text_aimed_at_ai_reviewers"
                    + (f": {flagged_ids}" if flagged_ids else ". It listed none, so leave this out"))
        return None
    if category == "not_peer_reviewed":
        if "lookup_paper" not in tools_named:
            return "cite the lookup_paper result, or leave this out if you didn't look the paper up"
        return None
    if not item.evidence:
        return "cite the sentence or tool result this is based on, or leave it out"
    return None


def _own_link_results(paper: Paper, state: AuditState, ok: bool) -> list[str]:
    return [record.ref for record in state.tools
            if record.ref and record.tool in ("inspect_repo", "check_link") and record.ok is ok
            and _about_this_paper(record, paper)]


def fill_setting(item: SettingItem, paper: Paper, state: AuditState) -> SettingItem:
    """Repair the bookkeeping, not the judgment.

    Qwen3 knows what the paper says but tends to cite the scan result (t3) in place of
    the sentence inside it, then repeats the mistake when told. The sentence is easy to
    find from here, so find it. The checks still run afterwards on the real text.
    """
    if item.status == "missing":
        return item
    if _sentence_refs(item.evidence):
        cited = [paper.by_id(ref) for ref in _sentence_refs(item.evidence)]
        # "We trained with a suitable learning rate" (s8) can't give a stated value, whatever
        # value the model typed next to it. Same repair as below, for a line that cites ids.
        if item.status == "stated" and SETTING_BY_KEY[item.name].needs_value and cited and all(cited) \
                and any(scans.mentions_setting(item.name, s.text) for s in cited) \
                and not any(re.search(r"\d", s.text) for s in cited):
            item = item.model_copy(update={"status": "vague"})
        return _vague_words(item, paper)
    hits = scans.setting_hits(paper, item.name)
    wanted = set(re.findall(r"\d+(?:\.\d+)?", item.value))
    matching = [s for s in hits if wanted & set(re.findall(r"\d+(?:\.\d+)?", s.text))]
    chosen = (matching or hits)[:2]
    update: dict = {"evidence": [s.id for s in chosen]}
    # "A suitable learning rate" can't be stated, whatever the model thinks.
    if item.status == "stated" and SETTING_BY_KEY[item.name].needs_value and chosen \
            and not any(re.search(r"\d", s.text) for s in chosen):
        update["status"] = "vague"
    item = item.model_copy(update=update)
    return _vague_words(item, paper)


# "Standard transforms" names no transform. A value made only of words like these
# doesn't tell a reader what to do, so it can't count as stated.
_VAGUE_RE = re.compile(r"\b(standard|usual|common(?:ly used)?|typical|default|conventional|"
                       r"appropriate|suitable|reasonable|well[- ]known|as in prior work|"
                       r"following prior work|tuned|chosen empirically)\b", re.I)


_GENERIC_WORDS = {
    "a", "an", "the", "of", "for", "with", "and", "or", "to", "in", "on", "we", "use", "used", "using",
    "transform", "transforms", "transformation", "transformations", "augmentation", "augmentations",
    "data", "image", "images", "preprocessing", "pre", "processing", "setting", "settings",
    "hyperparameter", "hyperparameters", "parameter", "parameters", "technique", "techniques",
    "method", "methods", "practice", "practices", "procedure", "procedures", "value", "values",
    "choice", "choices", "configuration", "regularization", "schedule", "optimizer", "recipe", "way"}


def _vague_words(item: SettingItem, paper: Paper) -> SettingItem:
    """Applies to settings that don't need a number. A standard split of a public
    dataset is a real answer, so data_split is left alone."""
    setting = SETTING_BY_KEY[item.name]
    if item.status != "stated" or setting.needs_value or item.name == "data_split":
        return item
    value = item.value.strip()
    if value:
        # "default Adam" names an optimizer, "standard transforms" names nothing.
        left = [word for word in re.findall(r"[a-z0-9]+", _VAGUE_RE.sub(" ", value.lower()))
                if word not in _GENERIC_WORDS]
        vague = bool(_VAGUE_RE.search(value)) and not left
    else:
        cited = [paper.by_id(ref) for ref in _sentence_refs(item.evidence)]
        vague = bool(cited) and all(s and _VAGUE_RE.search(s.text) and not re.search(r"\d", s.text)
                                    for s in cited)
    return item.model_copy(update={"status": "vague"}) if vague else item


def fill_artifact(item: ArtifactItem, paper: Paper, state: AuditState) -> ArtifactItem:
    evidence = list(item.evidence)
    if item.status in ("claimed_broken", "promised_only", "on_request") and not _sentence_refs(evidence):
        statements = scans.availability_sentences(paper).get(item.kind, [])
        evidence.extend(s.id for s in statements[:1])
    status = item.status
    if status in ("promised_only", "on_request"):
        # c18: "available upon request" was recorded as promised_only. The wording decides
        # this one, so let the wording decide.
        cited = [paper.by_id(ref) for ref in _sentence_refs(evidence)]
        texts = " ".join(s.text for s in cited if s)
        if _ON_REQUEST.search(texts):
            status = "on_request"
        elif _PROMISED.search(texts):
            status = "promised_only"
    if not any(ref in _own_link_results(paper, state, True) + _own_link_results(paper, state, False)
               for ref in evidence):
        if item.status in ("claimed_broken", "released"):
            evidence.extend(_own_link_results(paper, state, True)[-1:])
        elif item.status == "could_not_check":
            evidence.extend(_own_link_results(paper, state, False)[-1:])
    return item.model_copy(update={"evidence": evidence, "status": status})


def fill_problem(item: ProblemItem, paper: Paper, state: AuditState) -> ProblemItem:
    item = with_claim(item)
    evidence = list(item.evidence)
    if item.category == "repo_disagrees":
        # The comparison already names the paper's sentence and the file's tool ref.
        for record in state.tools:
            differences = record.result.get("differs_from_paper") if record.tool == "read_repo_file" else None
            if differences and record.ref:
                evidence.extend(entry["in_paper"].split(":", 1)[0] for entry in differences[:2])
                evidence.append(record.ref)
        return item.model_copy(update={"evidence": list(dict.fromkeys(evidence))})
    if not _sentence_refs(evidence):
        flagged = scans.flagged_sentences(paper).get(item.category, [])
        if item.category == "release_claim_false":
            flagged = scans.availability_sentences(paper).get("code", [])
        evidence.extend(s.id for s in flagged[:2])
    return item.model_copy(update={"evidence": evidence})


def add_setting(item: SettingItem, paper: Paper, state: AuditState) -> None:
    state.settings[item.name] = SettingFinding(
        key=item.name, status=item.status, value=item.value,
        evidence=resolve(item.evidence, paper, state))


def add_artifact(item: ArtifactItem, paper: Paper, state: AuditState) -> None:
    state.artifacts[item.kind] = ArtifactFinding(
        kind=item.kind, status=item.status, note=item.note,
        evidence=resolve(item.evidence, paper, state))


def add_problem(item: ProblemItem, paper: Paper, state: AuditState) -> None:
    item = with_claim(item)
    sentences = _sentence_refs(item.evidence)
    claim = item.claim if item.claim in sentences else (sentences[0] if sentences else "")
    if any(p.category == item.category and [e.ref for e in p.claim] == ([claim] if claim else [])
           for p in state.problems):
        return
    rest = [ref for ref in item.evidence if ref != claim]
    evidence = resolve(rest, paper, state)
    if item.category == "number_mismatch":
        evidence.extend(e for e in _closest_results(claim, paper) if e.ref not in rest)
    state.problems.append(Problem(
        category=item.category, severity=item.severity, what=item.what.strip(),
        claim=resolve([claim], paper, state) if claim else [], evidence=evidence,
        open_question=item.open_question.strip()))


def _closest_results(claim: str, paper: Paper) -> list[Evidence]:
    """The results sentences nearest to a headline number, so a reader sees both sides."""
    for entry in scans.check_headline_numbers(paper, limit=50):
        if entry["sentence"].split(":", 1)[0] == claim:
            refs = [text.split(":", 1)[0] for text in entry["closest_results"]]
            return resolve(refs, paper, AuditState())
    return []


def links_to_check(paper: Paper) -> list[str]:
    """Repositories, and any other link in a sentence that offers code or trained models.
    Ordinary citations printed as links are left alone."""
    available = scans.availability_sentences(paper)
    offered = " ".join(s.text for kind in ("code", "weights") for s in available.get(kind, []))
    first = [url for url in paper.links if url in offered]
    return (first + [url for url in paper.links if is_repo_like(url) and url not in first])[:5]


def link_attempts(state: AuditState, url: str) -> tuple[int, bool]:
    """How many times a link was tried, and whether any try gave a real answer."""
    attempts, answered = 0, False
    target = url.rstrip("/")
    for record in state.tools:
        if record.tool in ("inspect_repo", "check_link") and \
                str(record.args.get("url", "")).rstrip("/") == target:
            attempts += 1
            answered = answered or record.ok
    return attempts, answered


def lookups_of_this_paper(state: AuditState, paper: Paper) -> list[ToolRecord]:
    """A lookup for some other word proves nothing about this paper's record."""
    title = set(re.findall(r"[a-z0-9]+", paper.title.lower()))
    found = []
    for record in state.tools:
        if record.tool != "lookup_paper":
            continue
        query = set(re.findall(r"[a-z0-9]+", str(record.args.get("query", "")).lower()))
        arxiv_id = paper.paper_id.removeprefix("arxiv-") if paper.paper_id.startswith("arxiv-") else None
        if len(title & query) >= max(1, len(title) // 2) or (arxiv_id and arxiv_id in str(record.args.get("query"))):
            found.append(record)
    return found


_ON_REQUEST = re.compile(r"\b(upon|on|by) request\b|contact the authors", re.I)
_PROMISED = re.compile(r"coming soon|will be (made )?(released|available|published|shared)|"
                       r"to be released|plan to release", re.I)


def _same_title(a: str | None, b: str | None) -> bool:
    words_a = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
    words_b = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    return bool(words_a) and len(words_a & words_b) / len(words_a | words_b) >= 0.8


def arxiv_id_of(paper: Paper) -> str | None:
    return paper.paper_id.removeprefix("arxiv-") if paper.paper_id.startswith("arxiv-") else None


def same_paper(record: ToolRecord, match: dict, paper: Paper) -> bool:
    """A record found by the paper's own arXiv id is about this paper even when the journal
    version has another title. That is how h02's retraction went unseen in the class project."""
    by_id = arxiv_id_of(paper)
    return bool(by_id and record.args.get("query") == by_id) or _same_title(match.get("title"), paper.title)


def _sides(evidence: list[Evidence]) -> dict[str, list[Evidence]]:
    return {"claim": [e for e in evidence if e.ref.startswith("s")],
            "evidence": [e for e in evidence if not e.ref.startswith("s")]}


def settle_facts(state: AuditState, paper: Paper | None) -> None:
    """Record what the tools already proved, however the run ended.

    None of this is a judgment call, so it shouldn't depend on the model remembering it.
    """
    if paper is None or paper.coverage != "full":
        return
    settled_release = any(p.category == "release_claim_false" for p in state.dismissed)
    for kind, finding in state.artifacts.items():
        if finding.status == "claimed_broken" and not settled_release and not any(
                p.category == "release_claim_false" for p in state.problems):
            state.problems.append(Problem(
                category="release_claim_false", severity="high",
                what=f"The paper says its {kind} is available, but the link is dead or empty.",
                decided_by="scan", **_sides(finding.evidence)))
    for record in state.tools:
        if record.tool != "lookup_paper" or not record.ok or \
                any(p.category == "retracted" for p in state.problems):
            continue
        for match in record.result.get("matches", []):
            if match.get("is_retracted") and same_paper(record, match, paper):
                state.problems.append(Problem(
                    category="retracted", severity="high",
                    what=f"The paper record for \"{match.get('title')}\" is marked as retracted.",
                    decided_by="scan", evidence=resolve([record.ref], paper, state) if record.ref else []))
    # What a sentence says about availability doesn't need a judgment either.
    for kind, sentences in scans.availability_sentences(paper).items():
        if kind in state.artifacts:
            continue
        for sentence in sentences:
            status = ("on_request" if _ON_REQUEST.search(sentence.text) else
                      "promised_only" if _PROMISED.search(sentence.text) else None)
            if status and not links_to_check(paper):
                state.artifacts[kind] = ArtifactFinding(
                    kind=kind, status=status, decided_by="scan", note="As the paper states.",
                    evidence=resolve([sentence.id], paper, state))
                break
    record_repo_facts(state, paper)
    links = links_to_check(paper)
    dead = [record for record in state.tools if record.ref and _repo_check_failed_for_real(record, paper)
            and _promised_at(record, paper)]
    if dead and not settled_release:
        # A working check showed the paper's own link is dead or a placeholder. Everything
        # the paper says is behind that link is missing too, not only the code.
        statements = scans.availability_sentences(paper)
        for kind in kinds_behind_links(paper):
            if kind in state.artifacts or kind not in statements:
                continue
            state.artifacts[kind] = ArtifactFinding(
                kind=kind, status="claimed_broken", decided_by="scan",
                note=f"The paper says its {kind} is at a link that a working check found dead or empty.",
                evidence=resolve([statements[kind][0].id, dead[-1].ref], paper, state))
        if not any(p.category == "release_claim_false" for p in state.problems) and any(
                f.status == "claimed_broken" for f in state.artifacts.values()):
            kind = next(k for k, f in state.artifacts.items() if f.status == "claimed_broken")
            state.problems.append(Problem(
                category="release_claim_false", severity="high",
                what=f"The paper says its {kind} is available, but the link is dead or empty.",
                decided_by="scan", **_sides(state.artifacts[kind].evidence)))
    if links and all(link_attempts(state, url)[0] and not link_attempts(state, url)[1] for url in links):
        # Every check of the paper's links failed. That says nothing about anything the
        # paper puts behind those links, not only the code (c16 was left with weights open).
        refs = _own_link_results(paper, state, False)[-1:]
        for kind in kinds_behind_links(paper):
            if kind in state.artifacts:
                continue
            state.artifacts[kind] = ArtifactFinding(
                kind=kind, status="could_not_check", decided_by="scan",
                note="The repository check failed every time, so nothing is known about it.",
                evidence=resolve(refs, paper, state))


def _promised_at(record: ToolRecord, paper: Paper) -> bool:
    """The paper itself says something of its own can be had at this exact link. A dead link to
    somebody else's repository isn't a broken promise, so it is never recorded without a reader."""
    url = str(record.result.get("url") or record.args.get("url") or "").rstrip("/")
    return any(url in s.text for sentences in scans.availability_sentences(paper).values() for s in sentences)


def kinds_behind_links(paper: Paper) -> list[str]:
    """The artifacts the paper says are at its repository link: always code, plus any kind
    named in a sentence that gives the link or talks about the repository."""
    links = [link.rstrip("/") for link in links_to_check(paper)]
    kinds = ["code"]
    for kind, sentences in scans.availability_sentences(paper).items():
        if kind != "code" and any(any(link in s.text for link in links)
                                  or re.search(r"\b(repository|github|repo)\b", s.text, re.I)
                                  for s in sentences):
            kinds.append(kind)
    return kinds


_REPO_FILE_FIELDS = {"weights": "weight_files", "configs": "config_files"}


def record_repo_facts(state: AuditState, paper: Paper | None) -> None:
    """A working check of the paper's own repository that lists checkpoints or config files
    settles those artifacts. In c01 the model saw weight_files in the result and still
    called the weights claimed_broken, three trials out of three."""
    if paper is None or paper.coverage != "full":
        return
    for record in state.tools:
        if record.tool != "inspect_repo" or not record.ok or not record.ref \
                or not _about_this_paper(record, paper) or _repo_check_failed_for_real(record, paper) \
                or record.result.get("exists") is not True:
            continue
        for kind, field in _REPO_FILE_FIELDS.items():
            files = record.result.get(field) or []
            current = state.artifacts.get(kind)
            if not files or (current and current.status not in ("could_not_check", "not_mentioned")):
                continue
            more = f" and {len(files) - 1} more" if len(files) > 1 else ""
            state.artifacts[kind] = ArtifactFinding(
                kind=kind, status="released", decided_by="scan",
                note=f"The repository linked from the paper has {files[0]}{more}.",
                evidence=resolve([record.ref], paper, state))


def protected_artifact(item: ArtifactItem, state: AuditState) -> str | None:
    """Don't let the model overwrite a release that a tool result already proved."""
    current = state.artifacts.get(item.kind)
    if current and current.decided_by == "scan" and current.status == "released" and item.status != "released":
        refs = ", ".join(e.ref for e in current.evidence) or "a tool result"
        return (f"{item.kind} is already recorded as released, because a working check of the "
                f"paper's repository lists it ({refs}). Leave {item.kind} out")
    return None


def hard_flags(state: AuditState, paper: Paper) -> dict[str, str]:
    """Hard problems that the code itself has a reason to suspect. A flag is a question,
    not an answer: the model still decides. See unresolved_flags for what happens when
    it tries to say yes and the checks reject the attempt."""
    flags: dict[str, str] = {}
    flagged = scans.flagged_sentences(paper)
    if flagged["number_mismatch"]:
        ids = ", ".join(s.id for s in flagged["number_mismatch"][:2])
        flags["number_mismatch"] = f"a headline number isn't in the results ({ids})"
    if flagged["hidden_prompt"]:
        ids = ", ".join(s.id for s in flagged["hidden_prompt"][:2])
        flags["hidden_prompt"] = f"text aimed at AI reviewers ({ids})"
    if flagged["unsupported_claim"] and not scans.has_comparison(paper):
        ids = ", ".join(s.id for s in flagged["unsupported_claim"][:2])
        flags["unsupported_claim"] = f"strong claim with no comparison in the paper ({ids})"
    for record in state.tools:
        if _repo_check_failed_for_real(record, paper):
            flags["release_claim_false"] = f"a link from the paper is dead or empty ({record.ref})"
        if record.tool == "read_repo_file" and record.result.get("differs_from_paper"):
            flags["repo_disagrees"] = f"the released config differs from the paper ({record.ref})"
        if record.tool == "lookup_paper" and record.ok and any(
                match.get("is_retracted") and same_paper(record, match, paper)
                for match in record.result.get("matches", [])):
            flags["retracted"] = f"the paper record says retracted ({record.ref})"
    return flags


def note_unresolved_flags(state: AuditState, paper: Paper | None) -> None:
    """c03: the scan flagged a false number, the model tried to record it, a format error
    rejected the line, and the run finished clean. A rejected attempt at a flagged hard
    problem is now kept as doubt, and the verdict rule turns it into CANNOT_TELL."""
    if paper is None or paper.coverage != "full":
        return
    recorded = {problem.category for problem in state.problems}
    state.unresolved_flags = [
        note
        for category, note in hard_flags(state, paper).items()
        if state.hard_attempts.get(category) and category not in recorded]


def note_repo_values(state: AuditState, paper: Paper, record: ToolRecord) -> None:
    """Keep config values for settings the paper leaves without a value (plan item 9)."""
    if not record.ok or not record.ref or not _about_this_paper(record, paper):
        return
    for entry in record.result.get("fills_missing", []):
        state.repo_values.setdefault(entry["setting"], RepoValue(
            value=entry["in_repo"], path=str(record.result.get("path", "")), ref=record.ref))
