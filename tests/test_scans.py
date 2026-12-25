from pathlib import Path

from credcheck.engine import scans
from credcheck.engine.paper import is_repo_like, load_file, normalize, parse_lines

PAPERS = Path(__file__).parent.parent / "eval" / "papers"


def lines(text):
    return [(line, None) for line in text.splitlines()]


def test_sections_and_sentence_ids():
    paper = load_file(PAPERS / "leafnet.txt", "p")
    assert paper.title.startswith("LeafNet-S")
    assert "Abstract" in paper.sections
    assert paper.sentences[0].id == "s1"
    assert paper.by_id("s1") is paper.sentences[0]
    assert paper.coverage == "full"


def test_references_are_not_searched():
    text = "# T\n\n## Abstract\n\nWe did a thing.\n\n## References\n\n[1] https://github.com/other/repo adam optimizer."
    paper = parse_lines(lines(text), "x", markdown=True)
    assert paper.links == []
    assert scans.setting_hits(paper, "optimizer") == []


def test_abbreviations_do_not_end_a_sentence():
    text = "# T\n\n## Abstract\n\nAs shown by Smith et al. We agree. See Fig. 2 for more."
    paper = parse_lines(lines(text), "x", markdown=True)
    assert [s.text for s in paper.sentences] == ["As shown by Smith et al. We agree.", "See Fig. 2 for more."]


def test_pdf_table_header_is_not_a_heading():
    paper = parse_lines(lines("Title\nAbstract\nWe test.\nmodel\n# layers\nmore words here."), "x")
    assert paper.sections == ["Front matter", "Abstract"]


def test_coverage_levels():
    assert parse_lines([], "x").coverage == "no_text"
    assert load_file(PAPERS / "alphadiagnose.txt", "p").coverage == "abstract_only"


def test_scan_finds_silent_settings_and_values():
    paper = load_file(PAPERS / "keyword_spotting.txt", "p")
    result = scans.scan_settings(paper)
    assert "batch_size" in result["no_mention"]
    assert "optimizer" in result["found"]


def test_headline_number_mismatch():
    bad = load_file(PAPERS / "fraudgraft.txt", "p")
    flagged = scans.check_headline_numbers(bad)
    assert flagged and flagged[0]["numbers_not_in_results"] == ["0.987"]
    assert scans.check_headline_numbers(load_file(PAPERS / "tinysent.txt", "p")) == []


def test_comparison_table_with_ours_row_counts_as_comparison():
    assert scans.has_comparison(load_file(PAPERS / "tinysent.txt", "p"))
    assert not scans.has_comparison(load_file(PAPERS / "hyperplan.txt", "p"))


def test_hidden_prompt_found_only_where_planted():
    assert scans.hidden_prompt_sentences(load_file(PAPERS / "cleardoc.txt", "p"))
    assert not scans.hidden_prompt_sentences(load_file(PAPERS / "tinysent.txt", "p"))


def test_test_set_use():
    assert scans.scan_claims(load_file(PAPERS / "session_graphs.txt", "p"))["test_set_use"]


def test_config_values_are_compared_with_the_paper():
    paper = load_file(PAPERS / "solarwindow.txt", "p")
    differing = "learning_rate: 0.0001\nbatch_size: 32\nepochs: 500\nhidden_size: 128\n"
    assert {d["setting"] for d in scans.compare_config(paper, differing)} == {
        "learning_rate", "batch_size", "training_length"}
    matching = 'lr = 1e-3\n"batch_size": 128,\nepochs: 200 # as in the paper\n'
    assert scans.compare_config(paper, matching) == []


def test_config_is_not_compared_when_the_paper_gives_no_value():
    paper = load_file(PAPERS / "keyword_spotting.txt", "p")
    assert scans.compare_config(paper, "learning_rate: 0.1\nbatch_size: 8\n") == []


def test_normalize_handles_ligatures():
    assert normalize("Classiﬁcation\n  task") == "classification task"


def test_repo_links():
    assert is_repo_like("https://github.com/a/b")
    assert not is_repo_like("http://image-net.org/challenges")


def test_rounding_and_percent_against_fraction_are_not_mismatches():
    def flagged(headline, results):
        text = f"# T\n\n## Abstract\n\nWe reach {headline} accuracy.\n\n## Results\n\nOurs got {results} accuracy."
        return scans.check_headline_numbers(parse_lines(lines(text), "x", markdown=True))
    assert not flagged("94.0%", "94.01")
    assert not flagged("94.2%", "0.942")
    assert not flagged("0.94", "94.2")
    assert flagged("0.987", "0.941")
    assert flagged("95.0%", "94.01")
