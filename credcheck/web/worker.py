"""Runs queued checks in background threads, so a page never waits for one."""

from __future__ import annotations

import logging
import sqlite3
import tempfile
import threading
import time
from pathlib import Path

from ..config import Config
from ..engine import audit, cards, findings
from ..engine.model import ClaudeModel, Model
from ..engine.offline import OfflineModel
from ..engine.outside import LiveOutside, Outside
from ..engine.paper import Paper, load_file
from ..engine.pdf import Unreadable
from ..engine.state import AuditState, Usage
from .db import Database

ENGINE_VERSION = 1  # raise this when a change to the checks should replace older reports
POLL_SECONDS = 1.0
TIDY_SECONDS = 3600

log = logging.getLogger("credcheck.worker")


class Failed(Exception):
    """The message is shown to the visitor."""


def make_model(config: Config) -> Model:
    if config.offline:
        return OfflineModel()
    return ClaudeModel(config.api_key, config.reader_model, config.reader_effort,
                       config.verifier_model, config.verifier_effort)


class Worker:
    def __init__(self, config: Config, db: Database, model: Model | None = None, outside: Outside | None = None) -> None:
        self.config, self.db = config, db
        self.model = model or (make_model(config) if config.can_check else None)
        self.outside = outside or LiveOutside()
        self.uploads = config.data_dir / "uploads"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        self.db.requeue_interrupted()
        if self.model:
            self._threads = [threading.Thread(target=self._loop, name=f"check-{n}", daemon=True)
                             for n in range(self.config.workers)]
        self._threads.append(threading.Thread(target=self._tidy_loop, name="tidy", daemon=True))
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=2)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                worked = self.run_one()
            except Exception:  # a database hiccup must not end the thread
                log.exception("worker loop")
                worked = False
            if not worked:
                self._stop.wait(POLL_SECONDS)

    def _tidy_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tidy()
            except Exception:
                log.exception("tidy")
            self._stop.wait(TIDY_SECONDS)

    def tidy(self) -> None:
        self.db.tidy(self.config.upload_days)
        for path in self.uploads.glob("*.pdf"):  # normally gone as soon as the paper is read
            row = self.db.get(path.stem)
            if (row is None and time.time() - path.stat().st_mtime > 600) or (row and row["status"] in ("done", "failed")):
                path.unlink(missing_ok=True)

    def run_one(self) -> bool:
        """Take the next paper in the queue. False when there was nothing to do."""
        if self.db.spent_today() >= self.config.daily_budget_usd:
            return False  # queued papers wait for tomorrow's budget
        row = self.db.claim()
        if row is None:
            return False
        usage, started = Usage(), time.monotonic()
        try:
            self._check(row, usage)
        except (Failed, Unreadable) as error:
            self.db.fail(row["id"], str(error))
        except Exception:
            log.exception("check failed for %s", row["id"])
            self.db.fail(row["id"], "Something went wrong on our side. Please try again later.")
        finally:
            self.db.add_spend(usage.cost_usd)
            log.info("checked %s in %.0fs: %d calls, %d+%d tokens, $%.4f", row["id"], time.monotonic() - started,
                     usage.calls, usage.input_tokens, usage.output_tokens, usage.cost_usd)
        return True

    def _check(self, row: sqlite3.Row, usage: Usage) -> None:
        paper = self._from_arxiv(row) if row["arxiv_id"] else self._from_upload(row)
        state = audit.run(paper, self.outside, self.model, lambda stage: self.db.set_stage(row["id"], stage), usage)
        if state.status == "error":
            log.warning("%s: %s", row["id"], state.stop_reason)
            raise Failed("The language model didn't give a usable answer. Please try again in a few minutes.")
        report = cards.build(state)
        self.db.finish(row["id"], report.model_dump_json(), "RETRACTED" if report.retracted else report.verdict,
                       report.score.total if report.score else None, ENGINE_VERSION,
                       authors_of(state, paper) if row["arxiv_id"] else [])

    def _from_arxiv(self, row: sqlite3.Row) -> Paper:
        with tempfile.TemporaryDirectory(dir=self.config.data_dir) as folder:
            found = self.outside.fetch_paper(row["arxiv_id"], Path(folder))
            if not found["ok"]:
                raise Failed("arXiv is not answering right now. Please try again in a few minutes." if found.get("retryable")
                             else f"{found['error']}.")
            self.db.set_paper(row["id"], found.get("title") or row["arxiv_id"], found.get("authors") or [], found.get("version"))
            return load_file(Path(found["path"]), f"arxiv-{row['arxiv_id']}", found.get("title"))

    def _from_upload(self, row: sqlite3.Row) -> Paper:
        path = self.uploads / f"{row['id']}.pdf"
        try:
            paper = load_file(path, "upload", row["title"] or None)
        except FileNotFoundError as error:
            raise Failed("The uploaded file is gone. Please upload it again.") from error
        finally:
            path.unlink(missing_ok=True)
        self.db.set_paper(row["id"], paper.title[:300], [], None)
        return paper


def authors_of(state: AuditState, paper: Paper) -> list[dict]:
    """OpenAlex author ids, only from a record that is certainly this paper's."""
    for record in state.tools:
        if record.tool == "lookup_paper" and record.ok:
            for match in record.result.get("matches", []):
                if findings.same_paper(record, match, paper):
                    return match.get("authors") or []
    return []
