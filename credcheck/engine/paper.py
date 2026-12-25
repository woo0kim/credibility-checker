"""Turn a PDF or text file into sections and numbered sentences.

Every sentence gets an id like s12. Tools show those ids and the model cites
them, so a finding always points at real text from the paper and the report
can print the sentence word for word. The model never has to retype a quote,
which is where a small model tends to make things up.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from pydantic import BaseModel

_NAMED_HEADINGS = (
    r"abstract|introduction|background|related work|preliminaries|method|methods|methodology|"
    r"approach|model|experiments?|experimental (setup|results|evaluation)|evaluation|results|"
    r"results and discussion|discussion|limitations|conclusions?|future work|acknowledg(e)?ments?|"
    r"references|bibliography|appendix(?: [a-z0-9]+)?|supplementary( material)?"
)
_NAMED_RE = re.compile(rf"^(?:{_NAMED_HEADINGS})[.:]?$", re.I)
_INLINE_ABSTRACT_RE = re.compile(r"^abstract\s*[—–:-]+\s*(\S.*)$", re.I)
_WRAPPED_LINE_END = re.compile(r"\b(and|or|of|the|a|an|in|on|to|with|for|by|from|that|which)$", re.I)
_NUMBERED_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[A-H]\.\d{0,2}|[IVX]{1,4}\.)\s+[A-Z][^\n]{2,70}$")
_MARKDOWN_RE = re.compile(r"^#{1,4}\s+(.+)$")
_URL_RE = re.compile(r"https?://[^\s)\]>,;\"']+", re.I)
_URL_BREAK_RE = re.compile(r"(https?://[^\s)\]>,;\"']*/)\s+(?=[A-Za-z0-9][\w.-]*/[\w.-]+)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_ARXIV_STAMP_RE = re.compile(r"^arXiv:\d{4}\.\d{4,5}", re.I)
_ABBREVIATIONS = ("et al.", "e.g.", "i.e.", "fig.", "figs.", "eq.", "eqs.", "vs.", "no.",
                  "sec.", "ref.", "refs.", "cf.", "tab.", "approx.", "resp.", "dr.", "prof.")

REPO_HOSTS = ("github.com", "gitlab.com", "bitbucket.org", "huggingface.co", "zenodo.org",
              "figshare.com", "drive.google.com", "osf.io", "kaggle.com", "paperswithcode.com")


class Sentence(BaseModel):
    id: str
    text: str
    section: str
    page: int | None = None
    hidden: bool = False  # drawn in white, in a tiny font, or off the page in the PDF


class Paper(BaseModel):
    paper_id: str
    title: str
    source: str
    sections: list[str]
    sentences: list[Sentence]
    links: list[str]  # links outside the reference list, so they're the paper's own
    emails: list[str] = []
    hidden_text: list[str] = []  # PDF text a reader can't see, see read_pdf

    def by_id(self, sentence_id: str) -> Sentence | None:
        return self._index().get(sentence_id)

    def _index(self) -> dict[str, Sentence]:
        cached = self.__dict__.get("_ids")
        if cached is None:
            cached = {s.id: s for s in self.sentences}
            self.__dict__["_ids"] = cached
        return cached

    def in_section(self, name: str) -> list[Sentence]:
        wanted = name.strip().lower()
        exact = [s for s in self.sentences if s.section.lower() == wanted]
        return exact or [s for s in self.sentences if wanted in s.section.lower()]

    @property
    def body(self) -> list[Sentence]:
        """Everything a claim can be checked against, so no references."""
        return [s for s in self.sentences if not _is_reference(s.section)]

    @property
    def coverage(self) -> str:
        """Do we have enough of the paper to say anything is missing from it?"""
        if not self.sentences:
            return "no_text"
        main = [s for s in self.body if not _is_front(s.section)]
        return "full" if len(main) >= 8 else "abstract_only"


def _is_reference(section: str) -> bool:
    return section.lower() in ("references", "bibliography")


def _is_front(section: str) -> bool:
    return section.lower() in ("front matter", "abstract")


def normalize(text: str) -> str:
    """Lowercase, undo ligatures, and collapse spaces, for matching only."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().lower()


def read_text_lines(path: Path) -> list[tuple[str, int | None]]:
    return [(line, None) for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]


def _heading_of(line: str, markdown: bool) -> str | None:
    stripped = line.strip()
    if markdown:
        marked = _MARKDOWN_RE.match(stripped)
        if marked:
            return marked.group(1).strip()
    # Table headers in PDFs are often a bare lowercase "model" or "method".
    if _NAMED_RE.match(stripped) and stripped[0].isupper():
        return stripped.rstrip(".:")
    if (_NUMBERED_RE.match(stripped) and not stripped.endswith((".", ",", ";"))
            and len(stripped.split()) <= 10 and not _WRAPPED_LINE_END.search(stripped)):
        return stripped
    return None


def _is_row(line: str) -> bool:
    """A table row, or something else that shouldn't be glued to the next line."""
    stripped = line.strip()
    if "|" in stripped:
        return True
    tokens = stripped.split()
    if not tokens:
        return False
    numeric = sum(bool(re.search(r"\d", token)) for token in tokens)
    return numeric >= 2 and numeric / len(tokens) >= 0.34 and len(tokens) <= 14


def _split_sentences(text: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z\[(\"0-9])", text)
    merged: list[str] = []
    for piece in pieces:
        if merged and merged[-1].lower().endswith(_ABBREVIATIONS):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return [piece.strip() for piece in merged if len(piece.strip()) > 1]


def parse_lines(lines: list[tuple[str, int | None]], source: str, title: str | None = None,
                paper_id: str = "paper", markdown: bool = False) -> Paper:
    """Group lines into sections, then number the sentences in reading order."""
    section = "Front matter"
    order = [section]
    sentences: list[Sentence] = []
    buffer: list[str] = []
    buffer_page: int | None = None
    found_title = title

    def add(text: str, page: int | None) -> None:
        sentences.append(Sentence(id=f"s{len(sentences) + 1}", text=text, section=section, page=page))

    def flush() -> None:
        nonlocal buffer, buffer_page
        if buffer:
            joined = re.sub(r"(\w)-\s+(?=[a-z])", r"\1", " ".join(buffer))
            # PDFs break long links at a slash: "https://github.com/" then "Owner/repo." on
            # the next line. Without this the paper's own repository is lost.
            joined = _URL_BREAK_RE.sub(r"\1", joined)
            for text in _split_sentences(re.sub(r"\s+", " ", joined)):
                add(text, buffer_page)
        buffer, buffer_page = [], None

    for raw, page in lines:
        line = raw.strip()
        if not line:
            flush()
            continue
        if _ARXIV_STAMP_RE.match(line) or re.fullmatch(r"\d{1,3}", line):
            continue
        if found_title is None and section == "Front matter":
            found_title = _MARKDOWN_RE.sub(r"\1", line).strip() if markdown else line
            continue
        if inline := _INLINE_ABSTRACT_RE.match(line):  # IEEE style: "Abstract—We propose ..."
            flush()
            section = "Abstract"
            if section not in order:
                order.append(section)
            line = inline.group(1)
        heading = _heading_of(line, markdown)
        if heading:
            flush()
            section = heading
            if section not in order:
                order.append(section)
            continue
        if _is_row(line):
            flush()
            add(line, page)
            continue
        if not buffer:
            buffer_page = page
        buffer.append(line)
    flush()

    links: list[str] = []
    for sentence in sentences:
        if _is_reference(sentence.section):
            continue
        for url in _URL_RE.findall(sentence.text):
            url = url.rstrip(".")
            if url not in links:
                links.append(url)

    emails: list[str] = []
    for sentence in sentences:
        if not _is_reference(sentence.section):
            emails.extend(e.rstrip(".") for e in _EMAIL_RE.findall(sentence.text) if e not in emails)

    return Paper(paper_id=paper_id, title=found_title or "Untitled", source=source, sections=order,
                 sentences=sentences, links=links, emails=emails)


def load_file(path: Path, paper_id: str, title: str | None = None) -> Paper:
    is_pdf = path.suffix.lower() == ".pdf"
    if is_pdf:
        from .pdf import read_pdf_safely
        lines, hidden = read_pdf_safely(path)
    else:
        lines, hidden = read_text_lines(path), []
    paper = parse_lines(lines, source=str(path), title=title, paper_id=paper_id, markdown=not is_pdf)
    return mark_hidden(paper, hidden)


def mark_hidden(paper: Paper, hidden: list[str]) -> Paper:
    """Flag the sentences that contain text a reader can't see."""
    if not hidden:
        return paper
    wanted = [normalize(text) for text in hidden]
    for sentence in paper.sentences:
        text = normalize(sentence.text)
        if any(piece in text or (len(text) >= 12 and text in piece) for piece in wanted):
            sentence.hidden = True
    paper.hidden_text = list(dict.fromkeys(hidden))[:20]
    return paper


def is_repo_like(url: str) -> bool:
    lowered = url.lower()
    return any(host in lowered for host in REPO_HOSTS)
