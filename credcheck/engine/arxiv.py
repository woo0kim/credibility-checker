"""arXiv ids, metadata and title search, at the pace arXiv asks for (one request per 3 seconds)."""

from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET
from typing import Callable, TypeVar

import httpx

from . import net
from .net import failure

T = TypeVar("T")
GAP_SECONDS = 3.0
API = "https://export.arxiv.org/api/query"
_NEW_ID = r"\d{4}\.\d{4,5}"
_OLD_ID = r"[a-z-]+(?:\.[A-Z]{2})?/\d{7}"
_BARE = re.compile(rf"^(?:arxiv:\s*)?({_NEW_ID}|{_OLD_ID})(?:v\d+)?$", re.I)
_LINK = re.compile(rf"arxiv\.org/(?:abs|pdf|html)/({_NEW_ID}|{_OLD_ID})", re.I)
_DOI = re.compile(rf"10\.48550/arxiv\.({_NEW_ID})", re.I)
_ATOM = {"a": "http://www.w3.org/2005/Atom"}

_lock = threading.Lock()
_last = 0.0


def parse_id(text: str) -> str | None:
    """The arXiv id in what somebody pasted: an id, a link or a DOI. The version is dropped,
    because the check always reads the latest one."""
    text = text.strip()
    found = _BARE.match(text) or _LINK.search(text) or _DOI.search(text)
    return found.group(1) if found else None


def throttled(call: Callable[[], T]) -> T:
    global _last
    with _lock:
        wait = _last + GAP_SECONDS - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            return call()
        finally:
            _last = time.monotonic()


def _query(params: dict) -> list[dict] | dict:
    try:
        response = throttled(lambda: net.get(API, params=params))
    except net.Refused as error:
        return failure(str(error))
    except httpx.HTTPError as error:
        return failure(f"arXiv could not be reached ({type(error).__name__})", retryable=True)
    if response.status != 200:
        return failure(f"arXiv returned HTTP {response.status}", retryable=True)
    try:
        return parse_feed(response.text)
    except ET.ParseError:
        return failure("arXiv sent an answer that could not be read", retryable=True)


def parse_feed(text: str) -> list[dict]:
    def words(node) -> str:
        return re.sub(r"\s+", " ", (node.text or "") if node is not None else "").strip()

    entries = []
    for entry in ET.fromstring(text).findall("a:entry", _ATOM):
        found = re.search(rf"/abs/({_NEW_ID}|{_OLD_ID})(?:v(\d+))?", words(entry.find("a:id", _ATOM)))
        if found:
            entries.append({"arxiv_id": found.group(1), "version": int(found.group(2) or 1),
                            "title": words(entry.find("a:title", _ATOM)),
                            "authors": [words(a) for a in entry.findall("a:author/a:name", _ATOM)],
                            "year": words(entry.find("a:published", _ATOM))[:4]})
    return entries


def by_id(arxiv_id: str) -> dict:
    found = _query({"id_list": arxiv_id})
    if isinstance(found, dict):
        return {**found, "arxiv_id": arxiv_id}
    if not found:
        return failure(f"arXiv has no paper {arxiv_id}", arxiv_id=arxiv_id)
    return {"ok": True, **found[0]}


def search_title(title: str, limit: int = 6) -> list[dict] | dict:
    words = re.findall(r"\w+", title)[:20]
    if not words:
        return []
    return _query({"search_query": " AND ".join(f"ti:{word}" for word in words), "max_results": str(limit)})
