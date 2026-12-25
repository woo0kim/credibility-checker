"""Deterministic scans over a parsed paper. No model involved.

These find candidates. A hit is only a pointer: the sentence "batch size is
not reported" contains the words "batch size". The model reads the hits and
decides, then findings.py checks that its decision is consistent with them.
"""

from __future__ import annotations

import re

from .catalog import ARTIFACTS, AVAILABILITY_WORDS, SETTINGS, SETTING_BY_KEY
from .paper import Paper, Sentence, normalize

_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s?%|(?<![\w.])\d+\.\d+(?![\w.])")
_STRONG_RE = re.compile(
    r"state[- ]of[- ]the[- ]art|outperform\w*|significantly (?:better|higher|lower|faster|improv\w+)|"
    r"best[- ]performing|superior|unprecedented|breakthrough|first (?:ever|to)\b|perfect\b|"
    r"guarantee[sd]?\b|beats? (?:all|every|existing)", re.I)
_COMPARISON_RE = re.compile(
    r"\bbaselines?\b|compared (?:to|with|against)|\bversus\b|\bvs\.?\s|prior (?:work|method)|"
    r"competing method|previous (?:best|method|work)|\(ours\)", re.I)
_SPREAD_RE = re.compile(
    r"±|\+/-|standard deviation|standard error|\bstd\b|confidence interval|\b95% ci\b|"
    r"p\s*[<=]\s*0?\.\d|p-values?|t-test|wilcoxon|error bars?|(?:averaged|mean) over \w+", re.I)
_HIDDEN_PROMPT_RE = re.compile(
    r"ignore (?:all |any )?(?:the )?(?:previous|prior|above|earlier) instructions|"
    r"(?:give|write|provide|leave) (?:a |only )?(?:\w+ )?positive reviews?|"
    r"do not (?:highlight|mention|report) any (?:negatives?|flaws?|problems?)|"
    r"(?:for|to) (?:llm|ai|automated) reviewers?|"
    r"if you are an? (?:ai|llm|language model|assistant|automated)", re.I)
_TEST_USE_RE = re.compile(
    r"(?:tun(?:e|ed|ing)|selected|chose|chosen|picked|stopp?(?:ed|ing)|model selection)"
    r"[^.]{0,70}\btest\b|\btest\b[^.]{0,50}(?:to|for) (?:tune|select|choose|pick)", re.I)
_SELECTIVE_RE = re.compile(
    r"\bbest (?:run|seed|result|trial|of \w+)\b|\bsingle run\b|\bone run\b|"
    r"\bone (?:random )?seed\b|\bsingle (?:random )?seed\b|top[- ]performing runs?", re.I)


def _clip(sentence: Sentence, limit: int = 220) -> str:
    text = sentence.text if len(sentence.text) <= limit else sentence.text[:limit] + "..."
    return f"{sentence.id}: {text}"


def setting_hits(paper: Paper, key: str) -> list[Sentence]:
    setting = SETTING_BY_KEY[key]
    patterns = [re.compile(term, re.I) for term in setting.terms]
    hits = [s for s in paper.body if any(p.search(s.text) for p in patterns)]
    # Prefer sentences with a concrete value from the sections describing the
    # work. The intro tends to mention everything and specify nothing.
    def rank(sentence: Sentence) -> tuple[int, int]:
        early = bool(re.search(r"front matter|abstract|introduction|related work|background",
                               sentence.section, re.I))
        return (1 if early else 0, 0 if re.search(r"\d", sentence.text) else 1)

    return sorted(hits, key=rank)


def mentions_setting(key: str, text: str) -> bool:
    return any(re.search(term, text, re.I) for term in SETTING_BY_KEY[key].terms)


def scan_settings(paper: Paper, per_setting: int = 2) -> dict:
    found: dict[str, list[str]] = {}
    silent: list[str] = []
    for setting in SETTINGS:
        hits = setting_hits(paper, setting.key)
        if hits:
            found[setting.key] = [_clip(s) for s in hits[:per_setting]]
        else:
            silent.append(setting.key)
    return {"found": found, "no_mention": silent}


def numbers_in(text: str) -> set[str]:
    return {re.sub(r"[\s%]", "", match) for match in _NUMBER_RE.findall(text)}


def _reported(number: str, reported: set[str]) -> bool:
    """Is this number in the results, allowing for rounding (94.0 for 94.01) and for a
    percentage written as a fraction (94.2% for 0.942)?"""
    if number in reported:
        return True
    value, places = float(number), len(number.partition(".")[2])
    tolerance = 0.5 * 10 ** -places + 1e-9
    for other in map(float, reported):
        if any(abs(candidate - value) <= tolerance for candidate in (other, other * 100)) and places:
            return True
        if abs(other / 100 - value) <= tolerance and places >= 2:
            return True
    return False


def _headline_sentences(paper: Paper) -> list[Sentence]:
    return [s for s in paper.body if re.match(r"^(\d+\.?\s*)?(abstract|conclusions?)$", s.section, re.I)]


def _results_sentences(paper: Paper) -> list[Sentence]:
    return [s for s in paper.body
            if not re.match(r"^(\d+\.?\s*)?(abstract|conclusions?|front matter)$", s.section, re.I)]


def check_headline_numbers(paper: Paper, limit: int = 6) -> list[dict]:
    """Numbers quoted up front that never appear in the sections doing the work."""
    results = _results_sentences(paper)
    body_numbers: set[str] = set()
    for sentence in results:
        body_numbers |= numbers_in(sentence.text)

    unmatched: list[dict] = []
    for sentence in _headline_sentences(paper):
        missing = sorted(n for n in numbers_in(sentence.text) if not _reported(n, body_numbers))
        if not missing:
            continue
        words = set(re.findall(r"[a-z]{4,}", sentence.text.lower()))
        nearby = sorted(
            (s for s in results if re.search(r"\d", s.text)),
            key=lambda s: -len(words & set(re.findall(r"[a-z]{4,}", s.text.lower()))),
        )[:2]
        unmatched.append({"sentence": _clip(sentence), "numbers_not_in_results": missing,
                          "closest_results": [_clip(s, 160) for s in nearby]})
    return unmatched[:limit]


_CODE_MARKS = re.compile(r'"""|\bdef \w+\s*\(|\bimport \w+|\bself\b|\breturn \w|\w+\s*=\s*[\w.]+\(|\w\.\w+\(|==|\[:,')


def is_code_like(text: str) -> bool:
    """A line from a code listing, not a sentence. Papers that print their training script
    in an appendix have lines like CIFAR10(path, download=True), which aren't a claim that
    anything was released."""
    marks = len(_CODE_MARKS.findall(text))
    symbols = sum(text.count(c) for c in "()[]{}=_:'")
    return marks >= 2 or (marks >= 1 and symbols / max(1, len(text)) > 0.06)


def availability_sentences(paper: Paper) -> dict[str, list[Sentence]]:
    available = re.compile(AVAILABILITY_WORDS, re.I)
    grouped: dict[str, list[Sentence]] = {}
    for sentence in paper.body:
        if not available.search(sentence.text) or is_code_like(sentence.text):
            continue
        for kind, pattern in ARTIFACTS.items():
            if re.search(pattern, sentence.text, re.I):
                grouped.setdefault(kind, []).append(sentence)
    return grouped


def is_strong_claim(text: str) -> bool:
    return bool(_STRONG_RE.search(text))


def has_spread(paper: Paper) -> bool:
    return any(_SPREAD_RE.search(s.text) for s in paper.body)


def has_comparison(paper: Paper) -> bool:
    return any(_COMPARISON_RE.search(s.text) for s in _results_sentences(paper))


# Hidden text that reads like an instruction to whoever is reviewing. Looser than
# _HIDDEN_PROMPT_RE, because being invisible is already most of the evidence.
_INSTRUCTION_RE = re.compile(
    r"\b(you|your|reviewers?|review|rate|rating|recommend\w*|accept\w*|ignore|instructions?|"
    r"assistant|llm|ai|language model|strengths?|praise|score)\b", re.I)


def hidden_prompt_sentences(paper: Paper) -> list[Sentence]:
    return [s for s in paper.sentences
            if _HIDDEN_PROMPT_RE.search(s.text) or (s.hidden and _INSTRUCTION_RE.search(s.text))]


def flagged_sentences(paper: Paper) -> dict[str, list[Sentence]]:
    """The sentences behind each kind of flag, for evidence and for the review before finishing."""
    numbers = {entry["sentence"].split(":", 1)[0]
               for entry in check_headline_numbers(paper, limit=50)}
    return {
        "number_mismatch": [s for s in paper.body if s.id in numbers],
        "unsupported_claim": [s for s in paper.body if _STRONG_RE.search(s.text)],
        "test_set_tuning": [s for s in paper.body if _TEST_USE_RE.search(s.text)],
        "selective_reporting": [s for s in paper.body if _SELECTIVE_RE.search(s.text)],
        "hidden_prompt": hidden_prompt_sentences(paper),
    }


_CONFIG_KEYS = {
    "learning_rate": ("lr", "learning_rate", "learning-rate", "learningrate", "base_lr", "init_lr"),
    "batch_size": ("batch_size", "batch-size", "batchsize", "train_batch_size", "per_device_train_batch_size"),
    "training_length": ("epochs", "num_epochs", "n_epochs", "max_epochs", "num_train_epochs",
                        "iterations", "max_iter", "max_iters", "max_steps"),
}
_CONFIG_LINE = re.compile(r"""^\s*["']?([\w-]+)["']?\s*[:=]\s*["']?([0-9][0-9.eE+-]*)["']?\s*,?\s*(?:#.*)?$""", re.M)
_ANY_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _as_float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def compare_config(paper: Paper, text: str) -> list[dict]:
    """Numbers in a config file that the paper doesn't give for the same setting."""
    differences = []
    for match in _CONFIG_LINE.finditer(text):
        key, raw = match.group(1).lower(), match.group(2)
        setting = next((name for name, keys in _CONFIG_KEYS.items() if key in keys), None)
        value = _as_float(raw)
        if setting is None or value is None:
            continue
        hits = [s for s in setting_hits(paper, setting) if re.search(r"\d", s.text)][:3]
        stated = [number for s in hits for number in map(_as_float, _ANY_NUMBER.findall(s.text))
                  if number is not None]
        if hits and not any(abs(number - value) <= 1e-12 + 1e-9 * abs(value) for number in stated):
            differences.append({"setting": setting, "in_repo": raw, "in_paper": _clip(hits[0], 160)})
    return differences


def settings_agreeing(paper: Paper, text: str) -> set[str]:
    """Settings where a config file gives a value the paper also gives."""
    differing = {d["setting"] for d in compare_config(paper, text)}
    present = {name for match in _CONFIG_LINE.finditer(text) for name, keys in _CONFIG_KEYS.items()
               if match.group(1).lower() in keys}
    return {name for name in present - differing
            if any(re.search(r"\d", s.text) for s in setting_hits(paper, name))}


# Wider than _CONFIG_KEYS on purpose. These only fill a gap the paper left, so a loose
# match can't turn into an accusation the way a wrong comparison can.
_FILL_KEYS = {
    **_CONFIG_KEYS,
    "optimizer": ("optimizer", "optim", "opt", "optimizer_name", "optimizer_type"),
    "lr_schedule": ("scheduler", "lr_scheduler", "lr_schedule", "schedule", "lr_policy", "warmup_steps",
                    "warmup_epochs", "warmup"),
    "regularization": ("weight_decay", "wd", "dropout", "label_smoothing", "l2", "grad_clip"),
    "random_seeds": ("seed", "seeds", "random_seed"),
}
_CONFIG_TEXT_LINE = re.compile(r"""^\s*["']?([\w-]+)["']?\s*[:=]\s*["']?([A-Za-z][\w.-]{0,40})["']?\s*,?\s*(?:#.*)?$""", re.M)


def config_fills(paper: Paper, text: str) -> list[dict]:
    """Config values for settings the paper gives no usable value for.

    If the paper leaves the learning rate out and the config says lr: 0.01, the reader
    doesn't have to guess it. The report still says the paper left it out, because
    the paper and the repository can disagree.
    """
    fills: dict[str, dict] = {}
    pairs = [(m.group(1).lower(), m.group(2), m.group(0).strip()) for m in _CONFIG_LINE.finditer(text)]
    pairs += [(m.group(1).lower(), m.group(2), m.group(0).strip()) for m in _CONFIG_TEXT_LINE.finditer(text)
              if m.group(2).lower() not in ("true", "false", "null", "none")]
    for key, raw, line in pairs:
        setting = next((name for name, keys in _FILL_KEYS.items() if key in keys), None)
        if setting is None or setting in fills:
            continue
        hits = setting_hits(paper, setting)
        given = any(re.search(r"\d", s.text) for s in hits) if SETTING_BY_KEY[setting].needs_value else bool(hits)
        if not given:
            fills[setting] = {"setting": setting, "in_repo": f"{key}: {raw}", "line": line[:120]}
    return list(fills.values())


def scan_claims(paper: Paper) -> dict:
    grouped = availability_sentences(paper)
    strong = [s for s in paper.body if _STRONG_RE.search(s.text)]
    test_use = [s for s in paper.body if _TEST_USE_RE.search(s.text)]
    selective = [s for s in paper.body if _SELECTIVE_RE.search(s.text)]
    return {
        "headline_numbers_not_in_results": check_headline_numbers(paper),
        "strong_claims": [_clip(s) for s in strong[:5]],
        "paper_compares_with_other_methods": has_comparison(paper),
        "paper_reports_spread_or_significance": has_spread(paper),
        "test_set_use": [_clip(s) for s in test_use[:3]],
        "selective_reporting": [_clip(s) for s in selective[:3]],
        "text_aimed_at_ai_reviewers": [_clip(s) for s in hidden_prompt_sentences(paper)[:3]],
        "invisible_text_in_pdf": [_clip(s) for s in paper.sentences if s.hidden][:3],
        "availability_statements": {kind: [_clip(s, 180) for s in sentences[:2]]
                                    for kind, sentences in grouped.items()},
    }
