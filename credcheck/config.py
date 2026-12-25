"""Settings, all from the environment. .env.example explains each one."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class Config:
    data_dir: Path = Path("data")
    site_url: str = "http://localhost:8000"
    contact_email: str = ""

    api_key: str = ""
    offline: bool = False  # a rule-based stand-in for the model, for development only
    reader_model: str = "claude-haiku-5-5"
    reader_effort: str = "medium"
    verifier_model: str = "claude-sonnet-5-6"
    verifier_effort: str = "low"

    daily_budget_usd: float = 3.0
    checks_per_visitor: int = 5
    searches_per_visitor: int = 30
    max_queue: int = 40
    workers: int = 2
    max_upload_mb: int = 20
    report_days: int = 30  # an arXiv report older than this is checked again when asked for
    upload_days: int = 30  # uploaded papers' reports are deleted after this
    trust_proxy: bool = False
    author_pages: bool = False

    @property
    def can_check(self) -> bool:
        return self.offline or bool(self.api_key)


def load_config() -> Config:
    load_dotenv()
    env, default = os.environ.get, Config()
    return Config(
        data_dir=Path(env("DATA_DIR") or default.data_dir),
        site_url=(env("SITE_URL") or default.site_url).rstrip("/"),
        contact_email=env("CONTACT_EMAIL") or "",
        api_key=env("ANTHROPIC_API_KEY") or "",
        offline=_flag("OFFLINE_DEMO"),
        reader_model=env("READER_MODEL") or default.reader_model,
        reader_effort=env("READER_EFFORT") or default.reader_effort,
        verifier_model=env("VERIFIER_MODEL") or default.verifier_model,
        verifier_effort=env("VERIFIER_EFFORT") or default.verifier_effort,
        daily_budget_usd=float(env("DAILY_BUDGET_USD") or default.daily_budget_usd),
        checks_per_visitor=int(env("CHECKS_PER_VISITOR") or default.checks_per_visitor),
        workers=int(env("WORKERS") or default.workers),
        trust_proxy=_flag("TRUST_PROXY"),
        author_pages=_flag("AUTHOR_PAGES"),
    )
