"""Read a PDF: its lines in order, and any text a person looking at the page wouldn't see.

PDFs from strangers are parsed in a separate process with limits on time and memory
(read_pdf_safely), so a hostile or broken file can't take the site down with it.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as raw

MAX_PAGES = 80
TINY_POINTS = 3.0
MIN_HIDDEN_CHARS = 12
PARSE_SECONDS = 60
PARSE_MEMORY = 1_500_000_000

Lines = list[tuple[str, int | None]]


class Unreadable(Exception):
    """The message is shown to the person who submitted the file."""


def read_pdf(path: Path) -> tuple[Lines, list[str]]:
    lines: Lines = []
    hidden: list[str] = []
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        raise Unreadable("This file could not be opened as a PDF. It may be damaged or password protected.") from error
    try:
        if len(document) > MAX_PAGES:
            raise Unreadable(f"This PDF has {len(document)} pages. The limit is {MAX_PAGES}.")
        for number in range(len(document)):
            page = document[number]
            text = page.get_textpage()
            content = text.get_text_range().replace("\r\n", "\n").replace("\ufffe", "-").replace("\x02", "-")
            lines.extend((line, number + 1) for line in content.split("\n"))
            hidden.extend(_hidden_spans(page, text))
            text.close()
            page.close()
    finally:
        document.close()
    return lines, hidden


def _hidden_spans(page: pdfium.PdfPage, text: pdfium.PdfTextPage) -> list[str]:
    """Runs of white, tiny or off-page text. White text only counts when the page around it
    is blank too, because white letters on a colored box are perfectly visible."""
    width, height = page.get_size()
    red, green, blue, alpha = (ctypes.c_uint() for _ in range(4))
    spans: list[tuple[str, list[tuple[float, float, float, float]], bool]] = []
    letters: list[str] = []
    boxes: list[tuple[float, float, float, float]] = []
    kind = ""

    def close() -> None:
        nonlocal letters, boxes
        joined = " ".join("".join(letters).split())
        if len(joined) >= MIN_HIDDEN_CHARS:
            spans.append((joined, boxes, kind == "white"))
        letters, boxes = [], []

    for index in range(text.count_chars()):
        code = raw.FPDFText_GetUnicode(text, index)
        letter = chr(code) if 0 < code < 0x110000 and not 0xD800 <= code < 0xE000 else ""
        if letter.isspace() or not letter:
            if letters:
                letters.append(" ")
            continue
        box = text.get_charbox(index, loose=True)
        now = ""
        if box[2] < 0 or box[0] > width or box[3] < 0 or box[1] > height:
            now = "outside"
        elif 0 < box[3] - box[1] < TINY_POINTS:
            now = "tiny"
        elif raw.FPDFText_GetFillColor(text, index, red, green, blue, alpha) and (
                alpha.value == 0 or min(red.value, green.value, blue.value) >= 250):
            now = "white"
        if now != kind:
            close()
            kind = now
        if now:
            letters.append(letter)
            boxes.append(box)
    close()
    candidates = [span for span in spans if span[2]]
    if not candidates:
        return [words for words, _, _ in spans]
    bitmap = page.render(scale=1, grayscale=True)
    try:
        pixels, stride = bytes(bitmap.buffer), bitmap.stride
        return [words for words, where, white in spans
                if not white or _looks_blank(where, pixels, stride, bitmap.width, bitmap.height)]
    finally:
        bitmap.close()


def _looks_blank(boxes, pixels: bytes, stride: int, width: int, height: int) -> bool:
    seen: list[int] = []
    for left, bottom, right, top in boxes:
        for y in range(max(0, int(height - top)), min(height, int(height - bottom) + 1)):
            seen.extend(pixels[y * stride + max(0, int(left)):y * stride + min(width, int(right) + 1)])
    # A stray line crossing the text shouldn't make it count as visible.
    return not seen or sum(value > 235 for value in seen) / len(seen) > 0.9


def _limit_memory() -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (PARSE_SECONDS, PARSE_SECONDS))
    if sys.platform == "linux":  # macOS doesn't enforce this one
        resource.setrlimit(resource.RLIMIT_AS, (PARSE_MEMORY, PARSE_MEMORY))


def read_pdf_safely(path: Path) -> tuple[Lines, list[str]]:
    """read_pdf in a process of its own, with no access to this one's keys."""
    try:
        done = subprocess.run([sys.executable, "-m", "credcheck.engine.pdf", str(path)], capture_output=True,
                              timeout=PARSE_SECONDS, cwd=Path(__file__).resolve().parents[2],
                              env={"PATH": "/usr/bin:/bin"})
    except subprocess.TimeoutExpired as error:
        raise Unreadable("This PDF took too long to read.") from error
    if done.returncode != 0:
        raise Unreadable("This PDF could not be read.")
    result = json.loads(done.stdout)
    if "error" in result:
        raise Unreadable(result["error"])
    return [(line, page) for line, page in result["lines"]], result["hidden"]


if __name__ == "__main__":
    _limit_memory()
    try:
        found_lines, found_hidden = read_pdf(Path(sys.argv[1]))
        answer = {"lines": found_lines, "hidden": found_hidden}
    except Unreadable as problem:
        answer = {"error": str(problem)}
    sys.stdout.write(json.dumps(answer))
