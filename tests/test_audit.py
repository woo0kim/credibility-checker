import json
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from credcheck.engine import cards
from credcheck.engine.findings import ProblemItem
from credcheck.engine.model import ClaudeModel, ModelError, Reading, cost_of
from credcheck.engine.state import Usage
from credcheck.engine.verdict import CLEAN, FAILED, GAPS, UNKNOWN, decide

from .helpers import Scripted, check


@pytest.mark.parametrize("paper,world,expected", [
    ("tinysent", "honest_complete", CLEAN), ("tinysent", "github_flaky", CLEAN), ("tinysent", "github_down", UNKNOWN),
    ("keyword_spotting", "gaps_only", GAPS), ("fraudgraft", "number_mismatch", FAILED), ("leafnet", "dead_repo", FAILED),
    ("edgemix", "placeholder_repo", FAILED), ("solarwindow", "repo_disagrees", FAILED), ("retinopathy", "retracted", FAILED),
    ("cleardoc", "hidden_prompt", FAILED), ("alphadiagnose", "abstract_only", UNKNOWN), ("beeacoustic", "config_fills_gaps", CLEAN)])
def test_verdicts(paper, world, expected):
    assert decide(check(paper, world)).label == expected


def test_a_clean_paper_never_uses_the_expensive_model():
    model = Scripted()
    check("tinysent", "honest_complete", model)
    assert model.jobs() == ["read"]


def test_an_accusation_needs_a_second_reader():
    model = Scripted()
    state = check("fraudgraft", "number_mismatch", model)
    assert model.jobs() == ["read", "verify"]
    assert state.problems[0].what == "Plain finding." and state.problems[0].open_question == "Which run?"


@pytest.mark.parametrize("paper,world", [("fraudgraft", "number_mismatch"), ("leafnet", "dead_repo"),
                                         ("solarwindow", "repo_disagrees")])
def test_an_accusation_the_second_reader_rejects_stays_out(paper, world):
    state = check(paper, world, Scripted(holds=False))
    assert decide(state).label != FAILED
    assert state.dismissed and not [c for c in cards.build(state).cards if c.tone == "fail"]


def test_if_nobody_can_confirm_it_the_report_neither_accuses_nor_clears():
    assert decide(check("fraudgraft", "number_mismatch", Scripted(fail=("verify",)))).label == UNKNOWN


def test_a_retraction_on_record_needs_no_second_reader():
    model = Scripted(holds=False)
    assert decide(check("retinopathy", "retracted", model)).label == FAILED
    assert "verify" not in model.jobs()


def test_rejected_findings_go_back_without_the_paper():
    def break_one(job, reading):
        if job == "read":
            reading.settings[0].evidence = ["s9999"]
    model = Scripted(break_one)
    state = check("tinysent", "honest_complete", model)
    assert model.jobs() == ["read", "repair"]
    read, repair = (text for _, text in model.asked)
    assert "s9999" in repair and len(repair) < len(read)
    assert decide(state).label == CLEAN


def test_a_serious_flag_the_model_ignores_cannot_end_clean():
    def ignore(job, reading):
        reading.problems = []
    state = check("fraudgraft", "number_mismatch", Scripted(ignore))
    assert decide(state).label == UNKNOWN


def test_a_model_failure_never_publishes_an_unconfirmed_accusation():
    def leave_out(job, reading):
        reading.settings = []
    state = check("fraudgraft", "number_mismatch", Scripted(leave_out, fail=("repair",)))
    assert state.status == "error" and state.problems == []


def test_a_paper_outside_machine_learning_gets_no_verdict():
    def off_topic(job, reading):
        reading.is_ml_experiment_paper = False
    report = cards.build(check("tinysent", "honest_complete", Scripted(off_topic)))
    assert (report.verdict, report.score, report.cards) == (UNKNOWN, None, [])


def test_made_up_problems_are_dropped():
    def invent(job, reading):
        reading.problems = [ProblemItem(category="number_mismatch", severity="high", what="wrong", evidence=["s2"])]
    model = Scripted(invent)
    assert not check("tinysent", "honest_complete", model).problems


def test_a_config_for_another_experiment_is_not_a_contradiction(tmp_path):
    from credcheck.engine import audit
    from credcheck.engine.outside import WorldOutside

    from .helpers import EVAL, load
    data = json.loads((EVAL / "worlds" / "repo_disagrees.json").read_text())
    files = next(iter(data["repos"].values()))["files"]
    files["configs/main.yaml"] = "learning_rate: 0.001\nbatch_size: 128\nepochs: 200\n"
    (tmp_path / "w.json").write_text(json.dumps(data))
    state = audit.run(load("solarwindow"), WorldOutside(tmp_path / "w.json"), Scripted())
    assert decide(state).label != FAILED


def test_a_code_link_on_any_site_is_checked_but_citations_are_not():
    from credcheck.engine import findings
    from credcheck.engine.paper import parse_lines
    text = ("# T\n\n## Abstract\n\nCode is available at https://coming.soon/x.\n\n## Method\n\n"
            "See https://www.mdpi.com/1 for the survey.")
    paper = parse_lines([(line, None) for line in text.splitlines()], "x", markdown=True)
    assert findings.links_to_check(paper) == ["https://coming.soon/x"]


# cards and score

def test_every_problem_card_has_a_claim_or_note_evidence_and_a_question():
    for paper, world in [("fraudgraft", "number_mismatch"), ("leafnet", "dead_repo"), ("solarwindow", "repo_disagrees"),
                         ("hyperplan", "sota_no_comparison"), ("cleardoc", "hidden_prompt")]:
        for card in cards.build(check(paper, world)).cards:
            assert card.claim or card.claim_note
            if card.group == "problems":
                assert card.evidence, (paper, card.title)
            if card.group in ("problems", "details"):
                assert card.question


def test_score_orders_papers_sensibly_and_is_capped():
    honest = cards.build(check("tinysent", "honest_complete")).score
    vague = cards.build(check("keyword_spotting", "gaps_only")).score
    failed = cards.build(check("fraudgraft", "number_mismatch")).score
    assert honest.total > vague.total > failed.total
    assert failed.total <= 40 and failed.capped
    assert honest.total == sum(part.points for part in honest.parts)


def test_no_score_for_retracted_or_undecided():
    retracted = cards.build(check("retinopathy", "retracted"))
    assert retracted.score is None and retracted.label == "Retracted"
    assert cards.build(check("tinysent", "github_down")).score is None


# the Claude client

class FakeClient:
    def __init__(self, text="{}", stop="end_turn", error=None):
        self.calls, self.text, self.stop, self.error = [], text, stop, error
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(
            stop_reason=self.stop, content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200, cache_creation_input_tokens=None,
                                  cache_read_input_tokens=0))


READING = json.dumps({"is_ml_experiment_paper": True, "settings": [], "artifacts": [], "problems": [],
                      "dismissed_flags": [], "summary": "x"})


def claude(client):
    return ClaudeModel("k", "claude-haiku-5-5", "medium", "claude-sonnet-5-6", "low", client=client)


def test_the_cheap_model_reads_and_the_spend_is_counted():
    client, usage = FakeClient(READING), Usage()
    assert claude(client).ask("read", "sys", "paper", Reading, usage).summary == "x"
    assert client.calls[0]["model"] == "claude-haiku-5-5"
    assert usage.cost_usd == pytest.approx(0.0002)


def test_schema_follows_the_api_rules():
    client = FakeClient(READING)
    claude(client).ask("read", "sys", "paper", Reading, Usage())
    schema = client.calls[0]["output_config"]["format"]["schema"]

    def walk(node):
        if isinstance(node, dict):
            assert not {"oneOf", "maxItems", "minimum", "maximum", "not"} & set(node)
            if node.get("type") == "object":
                assert node["additionalProperties"] is False and set(node["required"]) == set(node["properties"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(schema)


@pytest.mark.parametrize("client", [
    FakeClient(READING, stop="max_tokens"), FakeClient(READING, stop="refusal"), FakeClient("not json"),
    FakeClient(error=anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")))])
def test_every_kind_of_model_failure_is_one_error(client):
    with pytest.raises(ModelError):
        claude(client).ask("read", "sys", "paper", Reading, Usage())


def test_long_prompts_and_unknown_models_are_priced_high():
    assert cost_of("claude-haiku-5-5", 200_000, 0) == pytest.approx(0.10)
    assert cost_of("something-new", 1_000_000, 0) == pytest.approx(4.0)
