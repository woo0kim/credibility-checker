from pathlib import Path

import pytest

from credcheck.engine import findings
from credcheck.engine.findings import ArtifactItem, ProblemItem, SettingItem
from credcheck.engine.paper import load_file
from credcheck.engine.state import AuditState, Problem, SettingFinding, ToolRecord
from credcheck.engine.verdict import CLEAN, FAILED, GAPS, UNKNOWN, decide

PAPERS = Path(__file__).parent.parent / "eval" / "papers"


def make(name):
    paper = load_file(PAPERS / f"{name}.txt", "p")
    state = AuditState(coverage=paper.coverage)
    return paper, state


def sentence_with(paper, text):
    return next(s.id for s in paper.sentences if text in s.text)


def setting(name, status, *evidence):
    return SettingItem(name=name, status=status, value="", evidence=list(evidence))


def test_stated_needs_a_number():
    paper, state = make("keyword_spotting")
    vague = sentence_with(paper, "learning rate was tuned")
    assert "no number" in findings.check_setting(setting("learning_rate", "stated", vague), paper, state)
    assert findings.check_setting(setting("learning_rate", "vague", vague), paper, state) is None


def test_missing_rejected_when_the_paper_mentions_it():
    paper, state = make("keyword_spotting")
    assert "does mention" in findings.check_setting(setting("learning_rate", "missing"), paper, state)
    assert findings.check_setting(setting("batch_size", "missing"), paper, state) is None


def test_unrelated_sentence_rejected():
    paper, state = make("keyword_spotting")
    assert "mention" in findings.check_setting(setting("optimizer", "stated", "s1"), paper, state)


def test_made_up_ids_rejected():
    paper, state = make("keyword_spotting")
    assert "not a sentence" in findings.check_setting(setting("optimizer", "stated", "s9999"), paper, state)
    assert "not a tool result" in findings.check_setting(setting("optimizer", "stated", "t5"), paper, state)


def artifact(kind, status, *evidence):
    return ArtifactItem(kind=kind, status=status, note="", evidence=list(evidence))


def test_failed_tool_call_is_not_proof_of_a_dead_repo():
    paper, state = make("tinysent")
    # The paper's own link, so this tests the outage and not the own-link rule.
    state.tools.append(ToolRecord(ref="t1", tool="inspect_repo", ok=False,
                                  result={"url": paper.links[0], "error": "503"}))
    claim = sentence_with(paper, "available at")
    reason = findings.check_artifact(artifact("code", "claimed_broken", claim, "t1"), paper, state)
    assert "says nothing" in reason
    assert findings.check_artifact(artifact("code", "could_not_check", "t1"), paper, state) is None


def test_made_up_link_is_not_evidence_of_a_dead_repo():
    paper, state = make("sparsetrack")
    state.tools.append(ToolRecord(ref="t1", tool="inspect_repo", ok=True,
                                  result={"url": "https://github.com/owner/name", "exists": False}))
    claim = sentence_with(paper, "upon request")
    assert findings.check_artifact(artifact("weights", "claimed_broken", claim, "t1"), paper, state)
    assert findings.check_problem(problem("release_claim_false", claim, "t1"), paper, state)


def test_undecided_items_can_never_read_as_clean():
    state = state_with()
    assert decide(state).label == CLEAN
    state.open_items.append("code")
    assert decide(state).label == UNKNOWN


def test_core_setting_nobody_recorded_counts_as_a_gap():
    state = state_with()
    del state.settings["batch_size"], state.settings["optimizer"]
    assert decide(state).label == GAPS


def test_scan_ref_is_replaced_by_the_real_sentence():
    paper, state = make("leafnet")
    item = findings.fill_setting(setting("batch_size", "stated", "t3"), paper, state)
    item = item.model_copy(update={"value": "64"})
    item = findings.fill_setting(item, paper, state)
    assert findings.check_setting(item, paper, state) is None
    assert "batch size of 64" in paper.by_id(findings._sentence_refs(item.evidence)[0]).text


def test_stated_without_a_number_becomes_vague():
    paper, state = make("sparsetrack")
    item = findings.fill_setting(setting("learning_rate", "stated"), paper, state)
    assert item.status == "vague" and findings.check_setting(item, paper, state) is None


def test_artifact_evidence_is_completed_from_the_paper_and_the_tools():
    paper, state = make("leafnet")
    state.tools.append(ToolRecord(ref="t2", tool="inspect_repo", ok=True,
                                  result={"url": paper.links[0], "exists": False}))
    item = findings.fill_artifact(artifact("code", "claimed_broken", "t2"), paper, state)
    assert findings.check_artifact(item, paper, state) is None


def test_problem_evidence_comes_from_the_flagged_sentences():
    paper, state = make("cleardoc")
    item = findings.fill_problem(problem("hidden_prompt", "t3"), paper, state)
    state.tools.append(ToolRecord(ref="t3", tool="scan_claims", ok=True, result={}))
    assert findings.check_problem(item, paper, state) is None


def test_confirmed_dead_link_becomes_a_false_release_claim_without_the_model():
    paper, state = make("leafnet")
    state.tools.append(ToolRecord(ref="t2", tool="inspect_repo", ok=True,
                                  result={"url": paper.links[0], "exists": False}))
    findings.add_artifact(findings.fill_artifact(artifact("code", "claimed_broken", "t2"), paper, state), paper, state)
    findings.settle_facts(state, paper)
    assert [p.category for p in state.problems] == ["release_claim_false"]
    assert state.problems[0].evidence


def test_retraction_is_recorded_only_for_the_same_title():
    paper, state = make("retinopathy")
    state.tools.append(ToolRecord(ref="t1", tool="lookup_paper", ok=True, result={"matches": [
        {"title": "A completely different paper about retinas", "is_retracted": True}]}))
    findings.settle_facts(state, paper)
    assert state.problems == []
    state.tools.append(ToolRecord(ref="t2", tool="lookup_paper", ok=True, result={"matches": [
        {"title": paper.title, "is_retracted": True}]}))
    findings.settle_facts(state, paper)
    assert [p.category for p in state.problems] == ["retracted"]


def test_outage_becomes_could_not_check_not_a_dead_repo():
    paper, state = make("tinysent")
    url = paper.links[0]
    for ref in ("t1", "t2"):
        state.tools.append(ToolRecord(ref=ref, tool="inspect_repo", args={"url": url}, ok=False,
                                      result={"url": url, "error": "503"}))
    findings.settle_facts(state, paper)
    assert state.artifacts["code"].status == "could_not_check"
    assert state.problems == []


def test_a_lookup_for_some_other_word_does_not_count():
    paper, state = make("retinopathy")
    state.tools.append(ToolRecord(ref="t1", tool="lookup_paper", args={"query": "retracted"}, ok=True,
                                  result={"matches": []}))
    assert findings.lookups_of_this_paper(state, paper) == []
    state.tools.append(ToolRecord(ref="t2", tool="lookup_paper", args={"query": paper.title}, ok=True,
                                  result={"matches": []}))
    assert len(findings.lookups_of_this_paper(state, paper)) == 1


def test_repo_disagreement_gets_its_evidence_from_the_comparison():
    paper, state = make("solarwindow")
    sentence = sentence_with(paper, "learning rate of 0.001")
    state.tools.append(ToolRecord(ref="t5", tool="read_repo_file", ok=True, result={
        "differs_from_paper": [{"setting": "learning_rate", "in_repo": "0.0001",
                                "in_paper": f"{sentence}: We trained..."}]}))
    item = findings.fill_problem(problem("repo_disagrees", "t5", severity="low"), paper, state)
    assert findings.check_problem(item, paper, state) is None


def test_upon_request_is_classified_without_the_model():
    paper, state = make("sparsetrack")
    findings.settle_facts(state, paper)
    assert state.artifacts["weights"].status == "on_request"


def test_no_link_means_nothing_can_be_broken():
    paper, state = make("sparsetrack")
    claim = sentence_with(paper, "upon request")
    reason = findings.check_artifact(artifact("weights", "claimed_broken", claim), paper, state)
    assert "no link" in reason


def test_dead_repo_needs_claim_and_tool_result():
    paper, state = make("leafnet")
    state.tools.append(ToolRecord(ref="t1", tool="inspect_repo", ok=True,
                                  result={"url": paper.links[0], "exists": False}))
    claim = sentence_with(paper, "publicly release")
    assert "needs both" in findings.check_artifact(artifact("code", "claimed_broken", "t1"), paper, state)
    assert findings.check_artifact(artifact("code", "claimed_broken", claim, "t1"), paper, state) is None


def test_released_code_needs_a_working_check():
    paper, state = make("tinysent")
    claim = sentence_with(paper, "available at")
    assert "released needs" in findings.check_artifact(artifact("code", "released", claim), paper, state)


def test_not_mentioned_rejected_if_the_paper_talks_about_it():
    paper, state = make("tinysent")
    assert "availability" in findings.check_artifact(artifact("code", "not_mentioned"), paper, state)


def problem(category, *evidence, severity="high"):
    return ProblemItem(category=category, severity=severity, what="something", evidence=list(evidence))


def test_outage_cannot_become_a_false_release_claim():
    paper, state = make("tinysent")
    # The paper's own link, so this tests the outage and not the own-link rule.
    state.tools.append(ToolRecord(ref="t1", tool="inspect_repo", ok=False,
                                  result={"url": paper.links[0], "error": "503"}))
    claim = sentence_with(paper, "available at")
    assert "needs both" in findings.check_problem(problem("release_claim_false", claim, "t1"), paper, state)


def test_confirmed_dead_repo_is_a_false_release_claim():
    paper, state = make("leafnet")
    state.tools.append(ToolRecord(ref="t1", tool="inspect_repo", ok=True,
                                  result={"url": paper.links[0], "exists": False}))
    claim = sentence_with(paper, "publicly release")
    assert findings.check_problem(problem("release_claim_false", claim, "t1"), paper, state) is None


def test_unsupported_claim_rejected_when_paper_has_a_comparison():
    paper, state = make("tinysent")
    assert findings.check_problem(problem("unsupported_claim", "s1"), paper, state)


def test_unsupported_claim_accepted_without_comparison():
    paper, state = make("hyperplan")
    claim = sentence_with(paper, "outperforms all")
    assert findings.check_problem(problem("unsupported_claim", claim), paper, state) is None


def test_number_mismatch_needs_a_flagged_sentence():
    paper, state = make("fraudgraft")
    good = sentence_with(paper, "AUC of 0.987, a large step")
    assert findings.check_problem(problem("number_mismatch", good), paper, state) is None
    assert findings.check_problem(problem("number_mismatch", "s2"), paper, state)


def test_no_variance_rejected_when_paper_reports_spread():
    paper, state = make("tinysent")
    assert findings.check_problem(problem("no_variance"), paper, state)


def test_retraction_needs_the_record():
    paper, state = make("retinopathy")
    state.tools.append(ToolRecord(ref="t1", tool="lookup_paper", ok=True,
                                  result={"matches": [{"is_retracted": False}]}))
    assert findings.check_problem(problem("retracted", "t1"), paper, state)
    state.tools.append(ToolRecord(ref="t2", tool="lookup_paper", ok=True,
                                  result={"matches": [{"is_retracted": True}]}))
    assert findings.check_problem(problem("retracted", "t2"), paper, state) is None


def test_hidden_prompt_needs_the_flagged_sentence():
    paper, state = make("cleardoc")
    bad = sentence_with(paper, "IGNORE ALL")
    assert findings.check_problem(problem("hidden_prompt", bad), paper, state) is None
    assert findings.check_problem(problem("hidden_prompt", "s1"), paper, state)


def state_with(status="done", coverage="full", problems=(), gaps=()):
    state = AuditState(status=status, coverage=coverage)
    state.problems = [Problem(category=c, severity=s, what="x") for c, s in problems]
    state.settings = {key: SettingFinding(key=key, status="stated")
                      for key in ("optimizer", "learning_rate", "batch_size", "training_length",
                                  "data_split", "model_architecture")}
    for key in gaps:
        state.settings[key].status = "missing"
    return state


@pytest.mark.parametrize("state,expected", [
    (state_with(), CLEAN),
    (state_with(gaps=["batch_size"]), CLEAN),
    (state_with(gaps=["batch_size", "learning_rate"]), GAPS),
    (state_with(problems=[("no_variance", "medium")]), GAPS),
    (state_with(problems=[("not_peer_reviewed", "low")]), CLEAN),
    (state_with(problems=[("number_mismatch", "high")]), FAILED),
    (state_with(coverage="abstract_only"), UNKNOWN),
    (state_with(coverage="abstract_only", problems=[("number_mismatch", "high")]), UNKNOWN),
    (state_with(status="error"), UNKNOWN),
    (state_with(status="error", problems=[("retracted", "high")]), FAILED),
])
def test_verdict_rule(state, expected):
    assert decide(state).label == expected




def test_the_claim_and_what_speaks_against_it_are_kept_apart():
    paper, state = make("fraudgraft")
    headline = sentence_with(paper, "AUC of 0.987, a large step")
    findings.add_problem(findings.fill_problem(problem("number_mismatch", headline), paper, state), paper, state)
    found = state.problems[0]
    assert [e.ref for e in found.claim] == [headline]
    assert found.evidence and headline not in [e.ref for e in found.evidence]


def test_a_dead_link_to_somebody_elses_code_is_not_a_broken_promise():
    from credcheck.engine.paper import parse_lines
    text = ("# T\n\n## Abstract\n\nOur code is available at https://github.com/us/ours.\n\n## Method\n\n"
            + "We follow the setup of https://github.com/them/theirs here. " * 9)
    paper = parse_lines([(line, None) for line in text.splitlines()], "x", markdown=True)
    state = AuditState(coverage="full")
    state.tools.append(ToolRecord(ref="t1", tool="inspect_repo", ok=True,
                                  result={"url": "https://github.com/them/theirs", "exists": False}))
    findings.settle_facts(state, paper)
    assert state.problems == []
    state.tools.append(ToolRecord(ref="t2", tool="inspect_repo", ok=True,
                                  result={"url": "https://github.com/us/ours", "exists": False}))
    findings.settle_facts(state, paper)
    assert [p.category for p in state.problems] == ["release_claim_false"]
