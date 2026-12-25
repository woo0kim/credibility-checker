"""The website. Pages are rendered here and work without JavaScript, checks run in the worker."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import re
import secrets
import shutil
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Annotated
from urllib.parse import urlencode, urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..config import Config, load_config
from ..engine import arxiv
from ..engine.cards import LABELS, Report
from ..engine.catalog import HARD_PROBLEMS, SETTINGS, SOFT_PROBLEMS
from ..engine.model import Model
from ..engine.outside import Outside
from .db import Database, QueueFull
from .worker import ENGINE_VERSION, Worker

HERE = Path(__file__).parent
PAGE_SIZE = 25
AUTHOR_MIN_PAPERS = 3
STAGES = {"": "Waiting for its turn", "fetching": "Getting the paper", "sources": "Checking links, code and the publication record",
          "reading": "Reading the paper", "verifying": "Double-checking what was found"}
SECURITY_HEADERS = {
    "Content-Security-Policy": ("default-src 'none'; style-src 'self'; script-src 'self'; img-src 'self' data:; "
                                "connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"),
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin",
    "Strict-Transport-Security": "max-age=31536000", "Permissions-Policy": "camera=(), microphone=(), geolocation=()"}


class Guard:
    """Caps request bodies, refuses forms posted from other sites, and adds the security headers.
    Written as plain ASGI so an oversized upload is cut off while it arrives."""

    def __init__(self, app, max_upload: int) -> None:
        self.app, self.max_upload = app, max_upload

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        limit = self.max_upload if scope["path"] == "/upload" else 64_000
        started, received = False, 0

        async def send_with_headers(message) -> None:
            nonlocal started
            if received > limit and not started:
                return  # the framework's own answer to the cut-off body. Ours follows below
            if message["type"] == "http.response.start":
                started = True
                message["headers"] = [*message["headers"],
                                      *((k.lower().encode(), v.encode()) for k, v in SECURITY_HEADERS.items())]
            await send(message)

        async def refuse(status: int, text: str) -> None:
            await PlainTextResponse(text, status, {"Connection": "close"})(scope, receive, send_with_headers)

        if scope["method"] == "POST" and not _same_site(headers):
            return await refuse(403, "This form has to be sent from our own page.")
        length = headers.get("content-length", "0")
        if not length.isdigit() or int(length) > limit:
            return await refuse(413, "That is too large.")

        class TooLarge(Exception):
            pass

        async def counted():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise TooLarge
            return message
        try:
            await self.app(scope, counted, send_with_headers)
        except TooLarge:
            pass
        if received > limit and not started:
            received = 0
            await refuse(413, "That is too large.")


def _same_site(headers: dict[str, str]) -> bool:
    if site := headers.get("sec-fetch-site"):
        return site in ("same-origin", "none")
    origin = headers.get("origin")
    return not origin or urlsplit(origin).netloc == headers.get("host")


def _date(stamp: float | None) -> str:
    if not stamp:
        return ""
    day = datetime.fromtimestamp(stamp, timezone.utc)
    return f"{day.day} {day:%B %Y}"


def _byline(authors: str, limit: int = 6) -> str:
    names = json.loads(authors)
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


def create_app(config: Config | None = None, model: Model | None = None, outside: Outside | None = None,
               start_worker: bool = True) -> FastAPI:
    config = config or load_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    db = Database(config.data_dir, "demo.db" if config.offline else "site.db")  # demo reports must never go public
    worker = Worker(config, db, model, outside)
    key_file = config.data_dir / "visitor.key"
    if not key_file.exists():
        key_file.write_bytes(secrets.token_bytes(32))
        key_file.chmod(0o600)
    visitor_key = key_file.read_bytes()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if start_worker:
            worker.start()
        yield
        worker.stop()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.db, app.state.worker = db, worker
    app.add_middleware(Guard, max_upload=config.max_upload_mb * 1_000_000 + 100_000)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    assets = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((HERE / "static").iterdir()))).hexdigest()[:10]
    labels = {**LABELS, "RETRACTED": "Retracted"}
    templates.env.globals.update(site_url=config.site_url, assets=assets, offline=config.offline,
                                 contact_email=config.contact_email, labels=labels, author_pages=config.author_pages)
    templates.env.filters.update(date=_date, byline=_byline)

    def page(request: Request, name: str, /, status: int = 200, cache: int = 0, **values) -> Response:
        response = templates.TemplateResponse(request, f"{name}.html", values, status_code=status)
        # Finished public pages are the same for everybody, so a CDN in front can serve them.
        response.headers["Cache-Control"] = f"public, max-age={cache}" if cache else "no-store"
        return response

    def message(request: Request, status: int, title: str, text: str) -> Response:
        return page(request, "message", status, title=title, text=text)

    def visitor(request: Request) -> str:
        address = request.client.host if request.client else ""
        if config.trust_proxy and (forwarded := request.headers.get("x-forwarded-for")):
            address = forwarded.split(",")[-1].strip()  # the one our own proxy added
        try:
            ip = ipaddress.ip_address(address)
            address = str(ipaddress.ip_network(f"{ip}/64", strict=False)) if ip.version == 6 else str(ip)
        except ValueError:
            pass
        return hmac.new(visitor_key, address.encode(), hashlib.sha256).hexdigest()[:32]

    def refusal(request: Request, who: str) -> Response | None:
        """Why a new check can't start now, or None after counting one against this visitor."""
        if not worker.model:
            return message(request, 503, "New checks are paused", "Finished reports are still available. Please come back later.")
        if db.spent_today() >= config.daily_budget_usd:
            return message(request, 503, "Today's checks are used up",
                           "We cap how many papers are checked per day. Finished reports are still available, and new checks open again after midnight UTC.")
        if not db.take(who, "check", config.checks_per_visitor):
            db.give_back(who, "check")
            return message(request, 429, "You've reached today's limit",
                           f"Each visitor can start {config.checks_per_visitor} new checks a day. Reports that already exist don't count.")
        return None

    def busy(request: Request, who: str) -> Response:
        db.give_back(who, "check")
        return message(request, 503, "The queue is full", "Many papers are waiting right now. Please try again in a few minutes.")

    def shown(report_id: str):
        row = db.get(report_id)
        if row is None:
            raise HTTPException(404)
        if row["hidden"]:
            raise HTTPException(410)
        return row

    def may_delete(request: Request, row) -> bool:
        return bool(row["delete_token"]) and hmac.compare_digest(
            request.cookies.get(f"delete_{row['id']}", "").encode(), row["delete_token"].encode())

    @app.get("/")
    def home(request: Request):
        return page(request, "home", cache=60, recent=db.recent(6), config=config)

    @app.post("/check")
    def check(request: Request, paper: Annotated[str, Form(max_length=500)] = ""):
        arxiv_id = arxiv.parse_id(paper)
        if arxiv_id is None:
            if len(paper.split()) >= 2 and "://" not in paper:
                return RedirectResponse("/search?" + urlencode({"q": paper.strip()}), 303)
            return message(request, 400, "That doesn't look like an arXiv paper",
                           "Paste an arXiv link such as arxiv.org/abs/1512.03385, an arXiv id, or a title. For a paper from anywhere else, upload its PDF.")
        if row := db.fresh(arxiv_id, config.report_days, ENGINE_VERSION):
            return RedirectResponse(f"/r/{row['id']}", 303)
        who = visitor(request)
        if refused := refusal(request, who):
            return refused
        try:
            return RedirectResponse(f"/r/{db.queue_arxiv(arxiv_id, config.max_queue)}", 303)
        except QueueFull:
            return busy(request, who)

    @app.post("/upload")
    def upload(request: Request, file: Annotated[UploadFile, File()], title: Annotated[str, Form(max_length=300)] = ""):
        if file.file.read(1024).find(b"%PDF-") < 0:
            return message(request, 400, "That isn't a PDF", "Please choose a PDF file of a paper.")
        file.file.seek(0)
        who = visitor(request)
        if refused := refusal(request, who):
            return refused
        report_id = "u-" + secrets.token_urlsafe(16)
        path = worker.uploads / f"{report_id}.pdf"
        with path.open("wb") as target:
            shutil.copyfileobj(file.file, target)
        try:
            token = db.queue_upload(report_id, " ".join(title.split()), config.max_queue)
        except QueueFull:
            path.unlink(missing_ok=True)
            return busy(request, who)
        response = RedirectResponse(f"/r/{report_id}", 303)
        response.set_cookie(f"delete_{report_id}", token, max_age=config.upload_days * 86_400, httponly=True,
                            samesite="strict", secure=config.site_url.startswith("https"))
        return response

    @app.get("/search")
    def search(request: Request, q: str = ""):
        q = " ".join(q.split())[:300]
        if not q:
            return RedirectResponse("/", 303)
        if not db.take(visitor(request), "search", config.searches_per_visitor):
            return message(request, 429, "Too many searches today", "Paste the paper's arXiv link instead.")
        found = arxiv.search_title(q)
        return page(request, "search", q=q, failed=isinstance(found, dict), papers=[] if isinstance(found, dict) else found)

    @app.get("/r/{report_id}")
    def report(request: Request, report_id: str):
        row = shown(report_id)
        running = row["status"] in ("queued", "running")
        if row["report"] is None:
            return page(request, "progress", row=row, stages=STAGES, ahead=db.place_in_queue(row) if row["status"] == "queued" else 0,
                        waiting_for_budget=row["status"] == "queued" and db.spent_today() >= config.daily_budget_usd)
        parsed = Report.model_validate_json(row["report"])
        groups = [(name, label, [c for c in parsed.cards if c.group == name]) for name, label in (
            ("problems", "Problems"), ("details", "Missing details"), ("materials", "Code and data"), ("confirmed", "Stated in the paper"))]
        public = row["arxiv_id"] is not None
        return page(request, "report", cache=300 if public and not running else 0, row=row, report=parsed,
                    groups=[g for g in groups if g[2]], running=running, public=public, can_delete=may_delete(request, row),
                    people=db.authors_of(report_id) if config.author_pages else [], upload_days=config.upload_days)

    @app.get("/api/r/{report_id}")
    def status(report_id: str):
        row = shown(report_id)
        return JSONResponse({"status": row["status"], "stage": STAGES.get(row["stage"], ""), "title": row["title"]},
                            headers={"Cache-Control": "no-store"})

    @app.post("/r/{report_id}/delete")
    def delete(request: Request, report_id: str):
        row = shown(report_id)
        if not may_delete(request, row):
            raise HTTPException(403)
        db.delete(report_id)
        (worker.uploads / f"{report_id}.pdf").unlink(missing_ok=True)
        response = message(request, 200, "Report deleted", "The report and everything we stored from your file are gone.")
        response.delete_cookie(f"delete_{report_id}")
        return response

    @app.post("/r/{report_id}/correction")
    def correction(request: Request, report_id: str, text: Annotated[str, Form(max_length=4000)] = "",
                   contact: Annotated[str, Form(max_length=200)] = ""):
        shown(report_id)
        if len(text.strip()) < 10:
            return message(request, 400, "Tell us a little more", "Please say which finding is wrong and why.")
        if not db.take(visitor(request), "correction", 10):
            return message(request, 429, "Too many messages today", "Please try again tomorrow.")
        db.add_correction(report_id, text.strip(), contact.strip())
        return message(request, 200, "Thank you", "We'll read this and correct the report if something in it is wrong.")

    @app.get("/reports")
    def reports(request: Request, p: int = 1):
        p = min(max(p, 1), 10_000)
        rows = db.recent(PAGE_SIZE + 1, (p - 1) * PAGE_SIZE)
        return page(request, "reports", cache=60, rows=rows[:PAGE_SIZE], p=p, more=len(rows) > PAGE_SIZE, total=db.public_count())

    @app.get("/author/{author_id}")
    def author(request: Request, author_id: str):
        papers = db.papers_by(author_id) if config.author_pages and re.fullmatch(r"A\d{1,14}", author_id) else []
        if not papers:
            raise HTTPException(404)
        scores = [row["score"] for row in papers if row["score"] is not None]
        enough = len(scores) >= AUTHOR_MIN_PAPERS
        return page(request, "author", cache=300, name=papers[0]["name"], author_id=author_id, papers=papers, scored=len(scores),
                    typical=round(median(scores)) if enough else None, least=AUTHOR_MIN_PAPERS)

    @app.get("/method")
    def method(request: Request):
        return page(request, "method", cache=3600, settings=SETTINGS, hard=HARD_PROBLEMS, soft=SOFT_PROBLEMS)

    @app.get("/privacy")
    def privacy(request: Request):
        return page(request, "privacy", cache=3600, config=config)

    @app.get("/terms")
    def terms(request: Request):
        return page(request, "terms", cache=3600)

    @app.get("/healthz")
    def healthz():
        db.public_count()
        return {"ok": True}

    @app.get("/robots.txt")
    def robots():
        return PlainTextResponse(f"User-agent: *\nDisallow: /search\nDisallow: /api/\nDisallow: /r/u-\nDisallow: /author/\n"
                                 f"Sitemap: {config.site_url}/sitemap.xml\n")

    @app.get("/sitemap.xml")
    def sitemap():
        urls = [f"{config.site_url}{path}" for path in ("/", "/reports", "/method")]
        urls += [f"{config.site_url}/r/{row['id']}" for row in db.recent(45_000)]
        body = "".join(f"<url><loc>{url}</loc></url>" for url in urls)
        return Response('<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                        f"{body}</urlset>", media_type="application/xml", headers={"Cache-Control": "public, max-age=3600"})

    texts = {404: ("Page not found", "There's nothing at this address. An uploaded paper's report is deleted after a while."),
             410: ("Report removed", "This report was taken down."),
             403: ("Not allowed", "Only the person who uploaded this paper can do that, from the same browser.")}

    @app.exception_handler(StarletteHTTPException)
    def http_error(request: Request, error: StarletteHTTPException):
        return message(request, error.status_code, *texts.get(error.status_code, ("That didn't work", "Please go back and try again.")))

    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, _: RequestValidationError):
        return message(request, 400, "Something is missing or too long", "Please go back and check what you entered.")

    return app
