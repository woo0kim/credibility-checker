"""Everything the check reads from outside: arXiv, GitHub, OpenAlex and links in the paper.

There are two implementations of the same interface. LiveOutside talks to
arXiv, GitHub and OpenAlex. WorldOutside answers from a JSON file, which is how
the evaluation stays repeatable and how outages get injected.

Failures come back as {"ok": False, "error": ..., "retryable": ...} and are never
raised. A failed check is not the same as a negative result, and the rest of the
system depends on keeping those two apart.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, urlparse

import httpx

from . import arxiv, net
from .net import failure

MAX_PDF_BYTES = 40_000_000
MAX_FILE_CHARS = 3000

_CODE_SUFFIXES = (".py", ".ipynb", ".r", ".jl", ".cpp", ".c", ".lua", ".m", ".sh", ".rs", ".go")
_CONFIG_SUFFIXES = (".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".conf")
_WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".h5", ".safetensors", ".npz")
_ENV_FILES = ("requirements.txt", "environment.yml", "environment.yaml", "pyproject.toml",
              "setup.py", "dockerfile", "uv.lock")
_PLACEHOLDER_RE = re.compile(r"coming soon|to be released|will be (released|uploaded|available)|"
                             r"under construction|work in progress|\btodo\b", re.I)


def link_result(url: str, status: int) -> dict:
    """Only 404 and 410 say a page is gone. Many publishers answer scripts with 401 or 403
    while the page opens fine in a browser, so that is a failed check and not a dead link."""
    if status in (404, 410) or 200 <= status < 400:
        return {"ok": True, "url": url, "status": status, "reachable": status < 400}
    return failure(f"HTTP {status}", retryable=status in (429, 500, 502, 503, 504), url=url, status=status)


def parse_github(url: str) -> tuple[str, str] | None:
    parsed = urlparse(url.strip())
    if parsed.netloc.lower() not in ("github.com", "www.github.com"):
        return None
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        return None
    return parts[0], parts[1].removesuffix(".git")


def summarize_repo(paths: list[str], readme: str) -> dict:
    """Facts about a file listing, shared by the live and simulated repos."""
    lowered = [path.lower() for path in paths]
    code = [p for p, low in zip(paths, lowered) if low.endswith(_CODE_SUFFIXES)]
    configs = [p for p, low in zip(paths, lowered)
               if low.endswith(_CONFIG_SUFFIXES) and not low.startswith((".github", "."))
               and "package" not in low]
    training = [p for p in code if re.search(r"train|main|run|fit|experiment", p, re.I)]
    weights = [p for p, low in zip(paths, lowered) if low.endswith(_WEIGHT_SUFFIXES)]
    env = [p for p, low in zip(paths, lowered) if low.rsplit("/", 1)[-1] in _ENV_FILES]
    return {
        "file_count": len(paths),
        "code_file_count": len(code),
        "training_code": training[:6],
        "config_files": configs[:8],
        "weight_files": weights[:5],
        "environment_files": env[:4],
        "looks_like_placeholder": not code or bool(_PLACEHOLDER_RE.search(readme) and len(code) <= 1),
        "readme_preview": readme[:500],
    }


class Outside(Protocol):
    def check_link(self, url: str) -> dict: ...
    def inspect_repo(self, url: str) -> dict: ...
    def read_repo_file(self, url: str, path: str, branch: str = "main") -> dict: ...
    def lookup_paper(self, query: str) -> dict: ...
    def fetch_paper(self, arxiv_id: str, into: Path) -> dict: ...


class WorldOutside:
    """A made-up slice of the internet, loaded from a JSON file."""

    def __init__(self, path: Path):
        self.root = path.parent
        self.world = json.loads(path.read_text(encoding="utf-8"))
        self.faults = dict(self.world.get("faults", {}))
        self._calls: dict[str, int] = {}

    def _fault(self, tool: str) -> dict | None:
        spec = self.faults.get(tool)
        if not spec:
            return None
        count = self._calls.get(tool, 0) + 1
        self._calls[tool] = count
        if count <= spec.get("fail_times", 0):
            return failure(spec.get("error", "simulated outage"), spec.get("retryable", True))
        return None

    def check_link(self, url: str) -> dict:
        if fault := self._fault("check_link"):
            return {**fault, "url": url}
        entry = self.world.get("links", {}).get(url.rstrip("/"))
        if entry and "error" in entry:  # recorded as failing, like a domain that doesn't resolve
            return failure(entry["error"], entry.get("retryable", True), url=url)
        if entry is None and url.rstrip("/") in self.world.get("repos", {}):
            exists = self.world["repos"][url.rstrip("/")].get("exists", True)
            entry = {"status": 200 if exists else 404}
        status = (entry or {"status": 404})["status"]
        return link_result(url, status)

    def inspect_repo(self, url: str) -> dict:
        if fault := self._fault("inspect_repo"):
            return {**fault, "url": url}
        if parse_github(url) is None:
            return {**self.check_link(url), "note": "not a GitHub repository, so only the link was checked"}
        repo = self.world.get("repos", {}).get(url.rstrip("/").removesuffix(".git"))
        if repo is None or not repo.get("exists", True):
            return {"ok": True, "url": url, "exists": False, "status": 404}
        files = repo.get("files", {})
        return {"ok": True, "url": url, "exists": True, "archived": repo.get("archived", False),
                "last_push": repo.get("last_push", "unknown"), "files": sorted(files)[:40],
                **summarize_repo(sorted(files), files.get("README.md", ""))}

    def read_repo_file(self, url: str, path: str, branch: str = "main") -> dict:
        if fault := self._fault("read_repo_file"):
            return {**fault, "url": url, "path": path}
        repo = self.world.get("repos", {}).get(url.rstrip("/").removesuffix(".git")) or {}
        text = repo.get("files", {}).get(path)
        if text is None:
            return failure(f"{path} not found in this repository", url=url, path=path)
        return {"ok": True, "url": url, "path": path, "text": text[:MAX_FILE_CHARS]}

    def lookup_paper(self, query: str) -> dict:
        if fault := self._fault("lookup_paper"):
            return {**fault, "query": query}
        if query in self.world.get("records_by_arxiv_id", {}):
            return {"ok": True, "query": query, "matches": [self.world["records_by_arxiv_id"][query]]}
        words = set(re.findall(r"[a-z0-9]+", query.lower()))
        matches = []
        for record in self.world.get("records", []):
            haystack = set(re.findall(r"[a-z0-9]+", f"{record.get('title', '')} {record.get('doi', '')}".lower()))
            if words and len(words & haystack) / len(words) >= 0.6:
                matches.append(record)
        return {"ok": True, "query": query, "matches": matches[:5]}

    def fetch_paper(self, arxiv_id: str, into: Path) -> dict:
        if fault := self._fault("fetch_paper"):
            return {**fault, "arxiv_id": arxiv_id}
        relative = self.world.get("papers", {}).get(arxiv_id)
        if relative is None:
            return failure(f"arXiv has no paper {arxiv_id}", arxiv_id=arxiv_id)
        # A live download also returns the arXiv title, so a recorded world can carry it.
        return {"ok": True, "path": str((self.root / relative).resolve()),
                "title": self.world.get("titles", {}).get(arxiv_id)}


class LiveOutside:
    """The real internet. Links come from untrusted papers, so every request goes through net.get."""

    def __init__(self) -> None:
        self.github_headers = {"Accept": "application/vnd.github+json"}
        if token := os.environ.get("GITHUB_TOKEN"):
            self.github_headers["Authorization"] = f"Bearer {token}"

    @staticmethod
    def _get(url: str, max_bytes: int = 3_000_000, **kwargs) -> net.Response | dict:
        try:
            return net.get(url, max_bytes=max_bytes, **kwargs)
        except net.Refused as error:
            return failure(str(error))
        except httpx.TimeoutException:
            return failure("timed out", retryable=True)
        except httpx.HTTPError as error:
            return failure(f"network error: {type(error).__name__}", retryable=True)

    def check_link(self, url: str) -> dict:
        response = self._get(url, max_bytes=0)
        if isinstance(response, dict):
            return {**response, "url": url}
        return link_result(url, response.status)

    def inspect_repo(self, url: str) -> dict:
        slug = parse_github(url)
        if slug is None:
            return {**self.check_link(url), "note": "not a GitHub repository, so only the link was checked"}
        owner, name = slug
        api = f"https://api.github.com/repos/{owner}/{name}"
        meta = self._get(api, headers=self.github_headers)
        if isinstance(meta, dict):
            return {**meta, "url": url}
        if meta.status == 404:
            return {"ok": True, "url": url, "exists": False, "status": 404}
        if meta.status != 200:
            return failure(f"GitHub returned HTTP {meta.status}", retryable=meta.status >= 500, url=url)
        info = meta.json()
        branch = info.get("default_branch", "main")
        tree = self._get(f"{api}/git/trees/{quote(branch, safe='')}", max_bytes=12_000_000,
                         params={"recursive": "1"}, headers=self.github_headers)
        if isinstance(tree, dict):
            return {**tree, "url": url}
        if tree.status == 409:  # GitHub's answer for an empty repository
            paths: list[str] = []
        elif tree.status != 200:
            return failure(f"GitHub returned HTTP {tree.status}", retryable=tree.status >= 500, url=url)
        else:
            paths = [item["path"] for item in tree.json().get("tree", []) if item["type"] == "blob"]
        readme = ""
        if found := next((path for path in paths if path.lower() == "readme.md"), None):
            raw = self._get(f"https://raw.githubusercontent.com/{owner}/{name}/{quote(branch)}/{found}")
            if not isinstance(raw, dict) and raw.status == 200:
                readme = raw.text
        return {"ok": True, "url": url, "exists": True, "archived": info.get("archived", False),
                "last_push": (info.get("pushed_at") or "unknown")[:10], "branch": branch,
                "files": paths[:40], **summarize_repo(paths, readme)}

    def read_repo_file(self, url: str, path: str, branch: str = "main") -> dict:
        slug = parse_github(url)
        if slug is None:
            return failure("only GitHub repositories can be read", url=url, path=path)
        owner, name = slug
        raw = self._get(f"https://raw.githubusercontent.com/{owner}/{name}/{quote(branch)}/{quote(path)}",
                        max_bytes=200_000)
        if isinstance(raw, dict):
            return {**raw, "url": url, "path": path}
        if raw.status != 200:
            return failure(f"{path} not found in this repository", url=url, path=path)
        return {"ok": True, "url": url, "path": path, "text": raw.text[:MAX_FILE_CHARS]}

    def lookup_paper(self, query: str) -> dict:
        params = {"per-page": "5", "select": ("id,display_name,publication_year,type,is_retracted,"
                                              "cited_by_count,doi,primary_location,authorships")}
        if key := os.environ.get("OPENALEX_API_KEY"):
            params["api_key"] = key
        if arxiv := re.fullmatch(r"\d{4}\.\d{4,5}", query.strip()):
            url = f"https://api.openalex.org/works/doi:10.48550/arXiv.{arxiv.group()}"
        else:
            url = "https://api.openalex.org/works"
            params["filter"] = "title.search:" + " ".join(re.sub(r"[^\w\s-]", " ", query).split())
        response = self._get(url, params=params)
        if isinstance(response, dict):
            return {**response, "query": query}
        if response.status == 404:
            return {"ok": True, "query": query, "matches": []}
        if response.status != 200:
            return failure(f"OpenAlex returned HTTP {response.status}", retryable=response.status >= 500, query=query)
        data = response.json()
        works = data["results"] if "results" in data else [data]
        return {"ok": True, "query": query, "matches": [self._record(work) for work in works]}

    @staticmethod
    def _record(work: dict) -> dict:
        source = (work.get("primary_location") or {}).get("source") or {}
        authors = [{"id": (a["author"].get("id") or "").rsplit("/", 1)[-1], "name": a["author"].get("display_name")}
                   for a in (work.get("authorships") or [])[:50] if a.get("author")]
        return {"title": work.get("display_name"), "year": work.get("publication_year"),
                "venue": source.get("display_name"), "venue_type": source.get("type"),
                "type": work.get("type"), "is_retracted": bool(work.get("is_retracted")),
                "cited_by": work.get("cited_by_count"), "doi": work.get("doi"), "authors": authors}

    def fetch_paper(self, arxiv_id: str, into: Path) -> dict:
        found = arxiv.by_id(arxiv_id)
        if not found["ok"]:
            return found
        response = arxiv.throttled(lambda: self._get(f"https://arxiv.org/pdf/{arxiv_id}",
                                                     max_bytes=MAX_PDF_BYTES))
        if isinstance(response, dict):
            return {**response, "arxiv_id": arxiv_id}
        if response.status != 200:
            return failure(f"arXiv returned HTTP {response.status}", retryable=response.status >= 500,
                           arxiv_id=arxiv_id)
        into.mkdir(parents=True, exist_ok=True)
        path = into / f"{arxiv_id.replace('/', '_')}.pdf"
        path.write_bytes(response.content)
        return {**found, "path": str(path)}
