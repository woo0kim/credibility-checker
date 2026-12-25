"""Everything the site stores, in one SQLite file. The reports table is also the job queue."""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DAY = 86_400
MAX_ATTEMPTS = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,            -- the arXiv id with / as _, or a random id for an upload
    arxiv_id TEXT UNIQUE,           -- NULL for an upload
    title TEXT NOT NULL DEFAULT '',
    authors TEXT NOT NULL DEFAULT '[]',
    version INTEGER,
    status TEXT NOT NULL,           -- queued, running, done or failed
    stage TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    attempts INTEGER NOT NULL DEFAULT 0,
    report TEXT,                    -- the last finished report, kept while a new check runs
    verdict TEXT,
    score INTEGER,
    engine INTEGER,
    hidden INTEGER NOT NULL DEFAULT 0,
    delete_token TEXT,
    queued_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS reports_queue ON reports (status, queued_at);
CREATE INDEX IF NOT EXISTS reports_recent ON reports (finished_at);
CREATE TABLE IF NOT EXISTS report_authors (
    report_id TEXT NOT NULL REFERENCES reports (id) ON DELETE CASCADE,
    author_id TEXT NOT NULL, name TEXT NOT NULL, PRIMARY KEY (report_id, author_id)
);
CREATE INDEX IF NOT EXISTS authors_reports ON report_authors (author_id);
CREATE TABLE IF NOT EXISTS spend (day INTEGER PRIMARY KEY, usd REAL NOT NULL, checks INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS visits (
    day INTEGER NOT NULL, visitor TEXT NOT NULL, action TEXT NOT NULL, count INTEGER NOT NULL,
    PRIMARY KEY (day, visitor, action)
);
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY, report_id TEXT NOT NULL REFERENCES reports (id) ON DELETE CASCADE,
    message TEXT NOT NULL, contact TEXT NOT NULL, created_at REAL NOT NULL, handled INTEGER NOT NULL DEFAULT 0
);
"""


class QueueFull(Exception):
    pass


def today() -> int:
    return int(time.time() // DAY)


class Database:
    def __init__(self, folder: Path, name: str = "site.db") -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / name
        self._local = threading.local()
        self._db.executescript(SCHEMA)

    @property
    def _db(self) -> sqlite3.Connection:
        """One connection per thread."""
        found = getattr(self._local, "db", None)
        if found is None:
            found = self._local.db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
            found.row_factory = sqlite3.Row
            found.execute("PRAGMA journal_mode = WAL")
            found.execute("PRAGMA synchronous = NORMAL")
            found.execute("PRAGMA foreign_keys = ON")
        return found

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    # Reports

    def get(self, report_id: str) -> sqlite3.Row | None:
        return self._db.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()

    def fresh(self, arxiv_id: str, max_age_days: int, engine: int) -> sqlite3.Row | None:
        """A report that can be shown as it is, or a check already under way."""
        return self._db.execute(
            "SELECT * FROM reports WHERE arxiv_id = ? AND (hidden OR status IN ('queued', 'running') OR "
            "(status = 'done' AND engine = ? AND finished_at > ?))",
            (arxiv_id, engine, time.time() - max_age_days * DAY)).fetchone()

    def queue_arxiv(self, arxiv_id: str, max_queue: int) -> str:
        report_id = arxiv_id.replace("/", "_")
        with self._write() as db:
            self._room(db, max_queue)
            db.execute(
                "INSERT INTO reports (id, arxiv_id, status, queued_at) VALUES (?, ?, 'queued', ?) "
                "ON CONFLICT (id) DO UPDATE SET status = 'queued', stage = '', error = '', attempts = 0, "
                "queued_at = excluded.queued_at WHERE status IN ('done', 'failed')",
                (report_id, arxiv_id, time.time()))
        return report_id

    def queue_upload(self, report_id: str, title: str, max_queue: int) -> str:
        """Returns the token that lets the person who uploaded the file delete the report."""
        token = secrets.token_urlsafe(24)
        with self._write() as db:
            self._room(db, max_queue)
            db.execute("INSERT INTO reports (id, title, status, queued_at, delete_token) VALUES (?, ?, 'queued', ?, ?)",
                       (report_id, title, time.time(), token))
        return token

    @staticmethod
    def _room(db: sqlite3.Connection, max_queue: int) -> None:
        if db.execute("SELECT count(*) FROM reports WHERE status IN ('queued', 'running')").fetchone()[0] >= max_queue:
            raise QueueFull

    def place_in_queue(self, row: sqlite3.Row) -> int:
        return self._db.execute("SELECT count(*) FROM reports WHERE status = 'queued' AND queued_at < ?",
                                (row["queued_at"],)).fetchone()[0]

    def delete(self, report_id: str) -> None:
        self._db.execute("DELETE FROM reports WHERE id = ?", (report_id,))

    def hide(self, report_id: str, hidden: bool) -> bool:
        return self._db.execute("UPDATE reports SET hidden = ? WHERE id = ?", (hidden, report_id)).rowcount == 1

    _PUBLIC = "arxiv_id IS NOT NULL AND report IS NOT NULL AND NOT hidden"

    def recent(self, limit: int, offset: int = 0) -> list[sqlite3.Row]:
        return self._db.execute(
            f"SELECT id, title, authors, verdict, score, finished_at FROM reports WHERE {self._PUBLIC} "
            "ORDER BY finished_at DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()

    def public_count(self) -> int:
        return self._db.execute(f"SELECT count(*) FROM reports WHERE {self._PUBLIC}").fetchone()[0]

    # The queue, used by the worker

    def requeue_interrupted(self) -> None:
        """After a restart. A paper that was running twice when the site went down is given up on."""
        with self._write() as db:
            db.execute("UPDATE reports SET status = 'failed', error = 'The check was interrupted. Please try again.' "
                       "WHERE status = 'running' AND attempts >= ?", (MAX_ATTEMPTS,))
            db.execute("UPDATE reports SET status = 'queued' WHERE status = 'running'")

    def claim(self) -> sqlite3.Row | None:
        return self._db.execute(
            "UPDATE reports SET status = 'running', stage = 'fetching', attempts = attempts + 1 WHERE id = ("
            "SELECT id FROM reports WHERE status = 'queued' ORDER BY queued_at LIMIT 1) RETURNING *").fetchone()

    def set_stage(self, report_id: str, stage: str) -> None:
        self._db.execute("UPDATE reports SET stage = ? WHERE id = ?", (stage, report_id))

    def set_paper(self, report_id: str, title: str, authors: list[str], version: int | None) -> None:
        self._db.execute("UPDATE reports SET title = ?, authors = ?, version = ? WHERE id = ?",
                         (title, json.dumps(authors), version, report_id))

    def finish(self, report_id: str, report: str, verdict: str, score: int | None, engine: int,
               authors: list[dict]) -> None:
        with self._write() as db:
            db.execute("UPDATE reports SET status = 'done', stage = '', error = '', report = ?, verdict = ?, score = ?, "
                       "engine = ?, finished_at = ? WHERE id = ?",
                       (report, verdict, score, engine, time.time(), report_id))
            db.execute("DELETE FROM report_authors WHERE report_id = ?", (report_id,))
            if db.execute("SELECT 1 FROM reports WHERE id = ?", (report_id,)).fetchone():
                db.executemany("INSERT OR IGNORE INTO report_authors VALUES (?, ?, ?)",
                               [(report_id, a["id"], a["name"]) for a in authors if a.get("id") and a.get("name")])

    def fail(self, report_id: str, error: str) -> None:
        """An older finished report stays up when a new check of the same paper fails."""
        self._db.execute("UPDATE reports SET status = CASE WHEN report IS NULL THEN 'failed' ELSE 'done' END, "
                         "stage = '', error = ? WHERE id = ?", (error, report_id))

    # Limits and spending

    def add_spend(self, usd: float) -> None:
        self._db.execute("INSERT INTO spend VALUES (?, ?, 1) ON CONFLICT (day) DO UPDATE SET "
                         "usd = usd + excluded.usd, checks = checks + 1", (today(), usd))

    def spent_today(self) -> float:
        row = self._db.execute("SELECT usd FROM spend WHERE day = ?", (today(),)).fetchone()
        return row["usd"] if row else 0.0

    def take(self, visitor: str, action: str, limit: int) -> bool:
        """Count one use. False when this visitor has none left today."""
        with self._write() as db:
            count = db.execute("INSERT INTO visits VALUES (?, ?, ?, 1) ON CONFLICT DO UPDATE SET count = count + 1 "
                               "RETURNING count", (today(), visitor, action)).fetchone()[0]
        return count <= limit

    def give_back(self, visitor: str, action: str) -> None:
        self._db.execute("UPDATE visits SET count = count - 1 WHERE day = ? AND visitor = ? AND action = ?",
                         (today(), visitor, action))

    # Corrections, authors, upkeep

    def add_correction(self, report_id: str, message: str, contact: str) -> None:
        self._db.execute("INSERT INTO corrections (report_id, message, contact, created_at) VALUES (?, ?, ?, ?)",
                         (report_id, message, contact, time.time()))

    def open_corrections(self) -> list[sqlite3.Row]:
        return self._db.execute("SELECT * FROM corrections WHERE NOT handled ORDER BY created_at").fetchall()

    def close_correction(self, number: int) -> bool:
        return self._db.execute("UPDATE corrections SET handled = 1 WHERE id = ?", (number,)).rowcount == 1

    def authors_of(self, report_id: str) -> list[sqlite3.Row]:
        return self._db.execute("SELECT author_id, name FROM report_authors WHERE report_id = ? ORDER BY rowid",
                                (report_id,)).fetchall()

    def papers_by(self, author_id: str) -> list[sqlite3.Row]:
        return self._db.execute(
            f"SELECT r.id, r.title, r.authors, r.verdict, r.score, r.finished_at, a.name FROM report_authors a "
            f"JOIN reports r ON r.id = a.report_id WHERE a.author_id = ? AND {self._PUBLIC} "
            "ORDER BY r.finished_at DESC", (author_id,)).fetchall()

    def tidy(self, upload_days: int) -> list[str]:
        """Drop old uploads and visitor counts. Returns the ids of the uploads that went."""
        self._db.execute("DELETE FROM visits WHERE day < ?", (today() - 1,))
        return [row["id"] for row in self._db.execute(
            "DELETE FROM reports WHERE arxiv_id IS NULL AND status IN ('done', 'failed') AND queued_at < ? RETURNING id",
            (time.time() - upload_days * DAY,)).fetchall()]

    def stats(self, days: int = 14) -> list[sqlite3.Row]:
        return self._db.execute("SELECT date(day * 86400, 'unixepoch') AS day, checks, usd FROM spend "
                                "WHERE day > ? ORDER BY day DESC", (today() - days,)).fetchall()
