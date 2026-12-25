import json

import httpx
import pytest

from credcheck.engine import arxiv, net
from credcheck.engine.outside import LiveOutside, WorldOutside, parse_github, summarize_repo


def world(tmp_path, data):
    path = tmp_path / "world.json"
    path.write_text(json.dumps(data))
    return WorldOutside(path)


def test_missing_repo_is_an_answer_not_a_failure(tmp_path):
    result = world(tmp_path, {"repos": {"https://github.com/a/b": {"exists": False}}}).inspect_repo("https://github.com/a/b")
    assert result["ok"] is True and result["exists"] is False


def test_transient_fault_clears_after_retry(tmp_path):
    outside = world(tmp_path, {"repos": {"https://github.com/a/b": {"files": {"train.py": "x"}}},
                               "faults": {"inspect_repo": {"fail_times": 1, "error": "503"}}})
    first = outside.inspect_repo("https://github.com/a/b")
    assert first["ok"] is False and first["retryable"] is True
    assert outside.inspect_repo("https://github.com/a/b")["exists"] is True


def test_non_github_link_is_treated_like_the_live_tool(tmp_path):
    outside = world(tmp_path, {"links": {"http://image-net.org/x": {"status": 200}}})
    result = outside.inspect_repo("http://image-net.org/x")
    assert result["reachable"] is True and "exists" not in result


def test_placeholder_repo_is_flagged():
    assert summarize_repo(["README.md", "LICENSE"], "Code coming soon")["looks_like_placeholder"]
    assert not summarize_repo(["train.py", "model.py", "README.md"], "How to train")["looks_like_placeholder"]


def test_parse_github():
    assert parse_github("https://github.com/a/b.git/") == ("a", "b")
    assert parse_github("https://github.com/a") is None
    assert parse_github("https://gitlab.com/a/b") is None


@pytest.mark.parametrize("url", ["http://localhost:1234/x", "http://127.0.0.1/", "http://169.254.169.254/latest",
                                 "http://[::1]/", "http://[::ffff:10.0.0.1]/", "http://0.0.0.0/",
                                 "http://100.64.0.1/", "http://example.com:22/"])
def test_live_links_cannot_reach_the_local_network(url):
    result = LiveOutside().check_link(url)
    assert result["ok"] is False and result["retryable"] is False


def test_live_refuses_non_http():
    assert LiveOutside().check_link("file:///etc/passwd")["ok"] is False


def test_a_blocked_check_is_not_a_dead_link(tmp_path):
    links = {"https://a.org/x": {"status": 403}, "https://a.org/y": {"status": 404}}
    outside = world(tmp_path, {"links": links})
    assert outside.check_link("https://a.org/x")["ok"] is False
    assert outside.check_link("https://a.org/y")["reachable"] is False


def fake_internet(monkeypatch, addresses, handler):
    """Names resolve from a dict, and every request that would go out lands in handler."""
    monkeypatch.setattr(net.socket, "getaddrinfo", lambda host, port, **_: [
        (2, 1, 6, "", (addresses[host], port))])
    real = httpx.Client
    monkeypatch.setattr(net.httpx, "Client",
                        lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs))


def test_the_connection_goes_to_the_address_that_was_checked(monkeypatch):
    seen = []

    def handler(request):
        seen.append((request.url.host, request.headers["host"], request.extensions["sni_hostname"]))
        return httpx.Response(200, content=b"hi")
    fake_internet(monkeypatch, {"site.org": "93.184.216.34"}, handler)
    assert net.get("https://site.org/a").text == "hi"
    assert seen == [("93.184.216.34", "site.org", "site.org")]


def test_a_redirect_to_a_private_address_is_refused(monkeypatch):
    fake_internet(monkeypatch, {"site.org": "93.184.216.34", "inside.org": "10.0.0.5"},
                  lambda request: httpx.Response(302, headers={"location": "http://inside.org/"}))
    with pytest.raises(net.Refused):
        net.get("https://site.org/a")


def test_a_token_is_not_sent_to_another_host(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        return httpx.Response(302, headers={"location": "https://other.org/"}) if len(seen) == 1 else httpx.Response(200)
    fake_internet(monkeypatch, {"site.org": "93.184.216.34", "other.org": "93.184.216.35"}, handler)
    net.get("https://site.org/a", headers={"Authorization": "Bearer secret"})
    assert seen == ["Bearer secret", None]


def test_large_answers_are_cut_off(monkeypatch):
    fake_internet(monkeypatch, {"site.org": "93.184.216.34"}, lambda r: httpx.Response(200, content=b"x" * 5000))
    with pytest.raises(net.Refused):
        net.get("https://site.org/a", max_bytes=1000)


@pytest.mark.parametrize("text,expected", [
    ("1512.03385", "1512.03385"), ("arXiv:1512.03385v2", "1512.03385"),
    ("https://arxiv.org/abs/1512.03385v1", "1512.03385"), ("https://arxiv.org/pdf/2404.00498.pdf", "2404.00498"),
    ("https://doi.org/10.48550/arXiv.2404.00498", "2404.00498"), ("cs/0112017", "cs/0112017"),
    ("Deep Residual Learning", None), ("https://example.com/1512.03385", None)])
def test_arxiv_ids(text, expected):
    assert arxiv.parse_id(text) == expected
