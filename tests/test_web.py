import json
import re
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from credcheck.config import Config
from credcheck.engine import arxiv
from credcheck.engine.outside import WorldOutside
from credcheck.web.app import create_app
from credcheck.web.db import Database, QueueFull

from .helpers import EVAL, Scripted

PDF = (EVAL / "papers" / "fixtures" / "terrasent.pdf").read_bytes()


class Site:
    def __init__(self, folder: Path, world="number_mismatch", paper="fraudgraft.txt", model=None, **settings):
        data = json.loads((EVAL / "worlds" / f"{world}.json").read_text())
        data["papers"] = {i: str(EVAL / "papers" / paper) for i in ("2501.00001", "2501.00002", "2501.00003", "cs/0112017")}
        (folder / "world.json").write_text(json.dumps(data))
        self.outside = WorldOutside(folder / "world.json")
        self.model = model or Scripted()
        self.config = replace(Config(data_dir=folder / "data", api_key="test-key"), **settings)
        self.app = create_app(self.config, self.model, self.outside, start_worker=False)
        self.client = TestClient(self.app, follow_redirects=False)
        self.db, self.worker = self.app.state.db, self.app.state.worker

    def check(self, paper="2501.00001", run=True):
        response = self.client.post("/check", data={"paper": paper})
        if run:
            self.worker.run_one()
        return response


@pytest.fixture
def site(tmp_path):
    return Site(tmp_path)


def test_from_a_link_to_a_report(site):
    response = site.check("https://arxiv.org/abs/2501.00001v2", run=False)
    assert response.headers["location"] == "/r/2501.00001"
    waiting = site.client.get("/r/2501.00001")
    assert "Waiting for its turn" in waiting.text and waiting.headers["cache-control"] == "no-store"
    assert site.worker.run_one()
    page = site.client.get("/r/2501.00001")
    for text in ("doesn&#39;t check out", "Claim</h4>", "Evidence</h4>", "Open question</h4>", "Which run?", "0.987"):
        assert text in page.text
    assert "public" in page.headers["cache-control"]
    assert "/r/2501.00001" in site.client.get("/").text and "/r/2501.00001" in site.client.get("/sitemap.xml").text
    assert site.client.get("/api/r/2501.00001").json()["status"] == "done"


def test_a_finished_report_is_reused_for_free(site):
    site.check()
    calls = len(site.model.asked)
    for _ in range(10):
        assert site.check().status_code == 303
    assert len(site.model.asked) == calls


def test_old_style_ids_work_in_addresses(site):
    assert site.check("cs/0112017").headers["location"] == "/r/cs_0112017"
    assert "arxiv.org/abs/cs/0112017" in site.client.get("/r/cs_0112017").text


def test_an_old_report_stays_up_while_and_after_a_new_check_fails(site):
    site.check()
    site.db._db.execute("UPDATE reports SET finished_at = 1000")
    site.check(run=False)
    page = site.client.get("/r/2501.00001")
    assert "A new check of this paper is running" in page.text and page.headers["cache-control"] == "no-store"
    site.model.fail = ("read",)
    site.worker.run_one()
    assert "Which run?" in site.client.get("/r/2501.00001").text


def test_a_failed_check_says_so_and_can_be_retried(tmp_path):
    site = Site(tmp_path, model=Scripted(fail=("read",)))
    site.check()
    assert "couldn&#39;t be checked" in site.client.get("/r/2501.00001").text or "couldn't be checked" in site.client.get("/r/2501.00001").text
    site.model.fail = ()
    site.check()
    assert "Which run?" in site.client.get("/r/2501.00001").text


def test_a_paper_arxiv_does_not_have(site):
    site.check("2501.99999")
    assert "arXiv has no paper 2501.99999" in site.client.get("/r/2501.99999").text


# Uploads

def upload(site, content=PDF, **data):
    return site.client.post("/upload", files={"file": ("a.pdf", content, "application/pdf")}, data=data)


def test_an_upload_stays_private_and_can_be_deleted(tmp_path):
    site = Site(tmp_path, "white_text")
    address = upload(site).headers["location"]
    assert re.fullmatch(r"/r/u-[\w-]{22}", address)
    site.worker.run_one()
    assert not list(site.worker.uploads.iterdir())
    page = site.client.get(address)
    assert 'content="noindex"' in page.text and page.headers["cache-control"] == "no-store" and "Delete this report" in page.text
    for path in ("/", "/reports", "/sitemap.xml"):
        assert address not in site.client.get(path).text
    stranger = TestClient(site.app, follow_redirects=False)
    assert "Delete this report" not in stranger.get(address).text
    assert stranger.post(f"{address}/delete").status_code == 403
    assert site.client.post(f"{address}/delete").status_code == 200
    assert site.client.get(address).status_code == 404


def test_only_pdfs_of_a_sane_size(tmp_path):
    site = Site(tmp_path, max_upload_mb=1)
    assert upload(site, b"<html>hello</html>").status_code == 400
    assert upload(site, b"%PDF-" + b"x" * 1_200_000).status_code == 413
    assert site.client.post("/check", content=b"paper=" + b"x" * 70_000,
                            headers={"content-type": "application/x-www-form-urlencoded"}).status_code == 413

    def stream():
        yield b'--a\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n\r\n%PDF-'
        for _ in range(30):
            yield b"x" * 100_000
    assert site.client.post("/upload", content=stream(), headers={"content-type": "multipart/form-data; boundary=a"}).status_code == 413
    assert not list(site.worker.uploads.iterdir())


def test_a_broken_pdf_gives_a_clear_message(site):
    address = upload(site, b"%PDF-1.7 broken").headers["location"]
    site.worker.run_one()
    assert "could not be opened as a PDF" in site.client.get(address).text


def test_old_uploads_are_deleted(tmp_path):
    site = Site(tmp_path, "white_text")
    address = upload(site).headers["location"]
    site.worker.run_one()
    site.check()
    site.db._db.execute("UPDATE reports SET queued_at = 1000")
    site.worker.tidy()
    assert site.client.get(address).status_code == 404
    assert site.client.get("/r/2501.00001").status_code == 200


# Limits

def test_each_visitor_has_a_daily_limit(tmp_path):
    site = Site(tmp_path, checks_per_visitor=2)
    assert [site.check(f"2501.0000{n}").status_code for n in (1, 2, 3)] == [303, 303, 429]
    assert site.check("2501.00001").status_code == 303


def test_forwarded_address_only_counts_behind_our_proxy(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    for folder, trust, last in (("a", False, 429), ("b", True, 303)):
        site = Site(tmp_path / folder, checks_per_visitor=1, trust_proxy=trust)
        codes = [site.client.post("/check", data={"paper": f"2501.0000{n}"},
                                  headers={"x-forwarded-for": f"spoofed, 9.9.9.{n}"}).status_code for n in (1, 2)]
        assert codes == [303, last]


def test_the_daily_budget_stops_new_checks_but_not_reports(tmp_path):
    site = Site(tmp_path, daily_budget_usd=1.0)
    site.check()
    site.check("2501.00002", run=False)
    site.db.add_spend(1.5)
    assert not site.worker.run_one()
    assert "after midnight UTC" in site.client.get("/r/2501.00002").text
    assert site.check("2501.00003", run=False).status_code == 503
    assert site.client.get("/r/2501.00001").status_code == 200


def test_money_spent_on_a_failed_check_is_counted(tmp_path):
    class Costly(Scripted):
        def ask(self, job, system, text, answer, usage, context=None):
            usage.cost_usd += 0.25
            return super().ask(job, system, text, answer, usage, context)
    site = Site(tmp_path, model=Costly(fail=("read",)))
    site.check()
    assert site.db.spent_today() == pytest.approx(0.25)


def test_a_full_queue_does_not_use_up_a_visitors_check(tmp_path):
    site = Site(tmp_path, max_queue=1, checks_per_visitor=2)
    assert site.check("2501.00001", run=False).status_code == 303
    assert site.check("2501.00002", run=False).status_code == 503
    site.worker.run_one()
    assert site.check("2501.00002", run=False).status_code == 303


def test_without_a_key_the_site_still_serves_reports(tmp_path):
    app = create_app(Config(data_dir=tmp_path / "data"), start_worker=False)
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.post("/check", data={"paper": "2501.00001"}).status_code == 503


def test_demo_reports_never_reach_the_real_site(tmp_path):
    demo = Site(tmp_path, offline=True)
    demo.check()
    assert "/r/2501.00001" in demo.client.get("/reports").text
    real = create_app(replace(demo.config, offline=False), demo.model, demo.outside, start_worker=False)
    assert TestClient(real).get("/r/2501.00001").status_code == 404


# Safety

def test_other_sites_cannot_submit_our_forms(site):
    for headers in ({"sec-fetch-site": "cross-site"}, {"origin": "https://evil.example"}):
        assert site.client.post("/check", data={"paper": "2501.00001"}, headers=headers).status_code == 403


def test_text_from_a_paper_cannot_become_markup(tmp_path):
    def attack(job, reading):
        reading.summary = "<script>alert(1)</script>"
    site = Site(tmp_path, model=Scripted(attack))
    site.check()
    page = site.client.get("/r/2501.00001")
    assert "<script>alert" not in page.text and "&lt;script&gt;alert" in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]


def test_a_hidden_report_is_gone_and_is_not_checked_again(site):
    site.check()
    site.db.hide("2501.00001", True)
    assert site.client.get("/r/2501.00001").status_code == 410
    assert "2501.00001" not in site.client.get("/reports").text
    site.check()
    assert site.client.get("/r/2501.00001").status_code == 410


def test_corrections_are_stored(site):
    site.check()
    assert site.client.post("/r/2501.00001/correction", data={"text": "The number is in Table 3."}).status_code == 200
    assert site.client.post("/r/2501.00001/correction", data={"text": "no"}).status_code == 400
    assert [c["message"] for c in site.db.open_corrections()] == ["The number is in Table 3."]


@pytest.mark.parametrize("path,code", [("/method", 200), ("/privacy", 200), ("/terms", 200), ("/reports?p=0", 200), ("/healthz", 200),
                                       ("/robots.txt", 200), ("/nothing", 404), ("/r/nothing", 404), ("/reports?p=x", 400)])
def test_pages(site, path, code):
    assert site.client.get(path).status_code == code


def test_title_search_offers_choices(site, monkeypatch):
    monkeypatch.setattr(arxiv, "search_title", lambda q: [
        {"arxiv_id": "2501.00001", "version": 1, "title": "Fraud <b>Graft</b>", "authors": ["A"], "year": "2025"}])
    assert site.check("fraud graft detection", run=False).headers["location"] == "/search?q=fraud+graft+detection"
    page = site.client.get("/search?q=fraud+graft").text
    assert 'value="2501.00001"' in page and "<b>Graft" not in page
    assert site.check("nonsense", run=False).status_code == 400


# Author pages

def test_author_pages_are_off_by_default_and_need_enough_papers(tmp_path):
    for folder, on in (("off", False), ("on", True)):
        (tmp_path / folder).mkdir()
        site = Site(tmp_path / folder, author_pages=on)
        for record in site.outside.world["records"]:
            record["authors"] = [{"id": "A123", "name": "Ada Example"}]
        site.check("2501.00001"), site.check("2501.00002")
        page = site.client.get("/author/A123")
        if not on:
            assert page.status_code == 404 and "/author/" not in site.client.get("/r/2501.00001").text
            continue
        assert "once at least 3 papers" in page.text and "/author/A123" in site.client.get("/r/2501.00001").text
        site.check("2501.00003")
        assert "The middle score of the 3" in site.client.get("/author/A123").text


# The queue

def test_interrupted_checks_run_again_but_not_forever(tmp_path):
    db = Database(tmp_path)
    db.queue_arxiv("2501.00001", 5)
    for _ in range(2):
        assert db.claim()["id"] == "2501.00001"
        db.requeue_interrupted()
    assert db.claim() is None and db.get("2501.00001")["status"] == "failed"


def test_a_paper_is_only_queued_once(tmp_path):
    db = Database(tmp_path)
    db.queue_arxiv("2501.00001", 1)
    with pytest.raises(QueueFull):
        db.queue_arxiv("2501.00002", 1)
    assert db.claim() and db.claim() is None


def test_the_background_threads_do_the_work(tmp_path):
    site = Site(tmp_path)
    with TestClient(create_app(site.config, site.model, site.outside), follow_redirects=False) as client:
        client.post("/check", data={"paper": "2501.00001"})
        for _ in range(100):
            if client.get("/api/r/2501.00001").json()["status"] == "done":
                break
            time.sleep(0.1)
        assert "Which run?" in client.get("/r/2501.00001").text
