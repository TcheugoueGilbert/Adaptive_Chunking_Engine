"""Heuristic document-type detection with confidence scores.

Four built-in types: ``markdown``, ``technical_documentation``, ``narrative``, ``plain_text``.

Design
------
1. :func:`extract_features` turns raw text into a small dictionary of *interpretable* numbers
   (header density, code fences, identifier ratio, pronoun ratio, ...).
2. One *scorer* per document type maps features to a raw score in ``[0, 1]``.
3. Scores are turned into probabilities with a temperature softmax; the top probability is the
   **confidence**, and the gap to the runner-up is the **margin**. Both are returned so the
   controller can decide what to do with an uncertain classification.

New types are added with :func:`register_scorer` - no existing code changes.
"""
from __future__ import annotations

import math
import re
from typing import Callable, Dict, List

from .utils import split_sentences

DOC_TYPES = ("markdown", "technical_documentation", "narrative", "plain_text")
SOFTMAX_TEMPERATURE = 6.0

_TECH_VOCAB = set("""api apis endpoint endpoints server client request response http https json yaml xml sql database schema
config configuration parameter parameters argument arguments function functions method methods class classes object objects
module modules package packages library libraries install installation deploy deployment docker container kubernetes
cli command commands flag flags environment variable variables token tokens authentication authorization error errors
exception exceptions log logs logging version versions dependency dependencies runtime compile build pipeline latency
throughput cache memory cpu gpu thread threads async query queries index indexes embedding embeddings vector vectors
model models inference algorithm interface implementation returns return default timeout retry payload header headers
protocol bytes buffer syntax string integer boolean array list dictionary""".split())
_PRONOUNS = set("he she they i we him her them his their my me our us himself herself".split())

_RE_MD_HEAD = re.compile(r"^\s{0,3}#{1,6}\s+\S", re.M)
_RE_HTML_HEAD = re.compile(r"<h[1-6][^>]*>", re.I)
_RE_FENCE = re.compile(r"^\s*(```|~~~)", re.M)
_RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
_RE_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+\S", re.M)
_RE_LINK = re.compile(r"\[[^\]]+\]\([^)]+\)")
_RE_BOLD = re.compile(r"(\*\*|__)[^*_\n]+\1")
_RE_TABLE = re.compile(r"^\s*\|.+\|\s*$", re.M)
_RE_IDENT = re.compile(r"\b[a-z]+_[a-z_0-9]+\b|\b[a-z]+[A-Z][A-Za-z0-9]+\b|\b\w+\(\)|\b\w+\.\w+\(|--[a-z][a-z-]+|\b[A-Z_]{4,}\b")
_RE_NUMBER = re.compile(r"\b\d+(?:\.\d+)*\b")
_RE_QUOTE = re.compile(r"[\u201c\u201d\"]")
_RE_WORD = re.compile(r"[A-Za-z']+")


def extract_features(text: str) -> Dict[str, float]:
    """Compute interpretable features used by the scorers (all deterministic).

    Returns a dict including raw counts and normalised ratios; see source for the full list.
    """
    words = _RE_WORD.findall(text)
    n_words = max(len(words), 1)
    lines = [l for l in text.splitlines() if l.strip()]
    n_lines = max(len(lines), 1)
    sents = split_sentences(text)
    sent_lens = [len(s.split()) for s in sents] or [0]
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    lower = [w.lower() for w in words]
    lower_start = sum(1 for x in sents if x[:1].islower()) / max(len(sents), 1)
    return {
        "lower_start_ratio": lower_start,
        "n_words": float(len(words)),
        "n_lines": float(n_lines),
        "md_headers": float(len(_RE_MD_HEAD.findall(text))),
        "html_headers": float(len(_RE_HTML_HEAD.findall(text))),
        "code_fences": float(len(_RE_FENCE.findall(text)) // 2 + (len(_RE_FENCE.findall(text)) % 2)),
        "inline_code": float(len(_RE_INLINE_CODE.findall(text))),
        "bullets": float(len(_RE_BULLET.findall(text))),
        "links": float(len(_RE_LINK.findall(text))),
        "bold": float(len(_RE_BOLD.findall(text))),
        "table_rows": float(len(_RE_TABLE.findall(text))),
        "tech_ratio": sum(w in _TECH_VOCAB for w in lower) / n_words,
        "ident_ratio": len(_RE_IDENT.findall(text)) / n_words,
        "number_ratio": len(_RE_NUMBER.findall(text)) / n_words,
        "pronoun_ratio": sum(w in _PRONOUNS for w in lower) / n_words,
        "past_ratio": sum(1 for w in lower if len(w) > 4 and w.endswith("ed")) / n_words,
        "quote_count": float(len(_RE_QUOTE.findall(text))),
        "avg_sentence_len": sum(sent_lens) / len(sent_lens),
        "avg_paragraph_words": sum(len(p.split()) for p in paras) / max(len(paras), 1),
        "n_paragraphs": float(len(paras)),
    }


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# --------------------------------------------------------------------------- #
# Scorers: features -> raw score in [0, 1]
# --------------------------------------------------------------------------- #
def score_markdown(f: Dict[str, float], text: str) -> float:
    """Markdown evidence: ATX headers / HTML headings dominate, then fences, lists, links, tables."""
    headers = f["md_headers"] + f["html_headers"]
    s = (0.50 * _clip(headers / 3.0)
         + 0.15 * _clip(f["code_fences"] / 2.0)
         + 0.10 * _clip(f["bullets"] / 4.0)
         + 0.10 * _clip((f["links"] + f["bold"]) / 3.0)
         + 0.15 * _clip(f["table_rows"] / 3.0))
    return _clip(s)


def score_technical(f: Dict[str, float], text: str) -> float:
    """Technical-documentation evidence: specialised vocabulary, identifiers, inline code,
    numbers (versions, limits), enumerated steps and *short* declarative sentences."""
    s = (0.45 * _clip(f["tech_ratio"] / 0.06)
         + 0.15 * _clip(f["ident_ratio"] / 0.03)
         + 0.10 * _clip(f["inline_code"] / 3.0)
         + 0.10 * _clip(f["number_ratio"] / 0.03)
         + 0.05 * _clip(f["bullets"] / 5.0)
         + 0.15 * (1.0 if 8 <= f["avg_sentence_len"] <= 22 else 0.4))
    # fiction cues pull the score down (a story about a "server room" is not documentation)
    s -= 0.25 * _clip(f["pronoun_ratio"] / 0.05) + 0.15 * _clip(f["quote_count"] / 6.0)
    # markdown-heavy text should win the markdown class, not this one
    s -= 0.15 * _clip((f["md_headers"] + f["html_headers"]) / 3.0)
    return _clip(s)


def score_narrative(f: Dict[str, float], text: str) -> float:
    """Narrative evidence: third/first-person pronouns, past tense, dialogue quotes,
    long flowing sentences and long paragraphs, with little technical vocabulary."""
    s = (0.30 * _clip(f["pronoun_ratio"] / 0.05)
         + 0.20 * _clip(f["past_ratio"] / 0.035)
         + 0.15 * _clip(f["quote_count"] / 6.0)
         + 0.15 * (1.0 if f["avg_sentence_len"] >= 12 else f["avg_sentence_len"] / 12.0)
         + 0.20 * _clip(f["avg_paragraph_words"] / 60.0))
    s -= 0.30 * _clip(f["tech_ratio"] / 0.05) + 0.3 * _clip((f["md_headers"] + f["html_headers"]) / 2.0)
    s -= 0.60 * _clip(f["lower_start_ratio"] / 0.5)   # sentences starting in lower case => informal notes
    return _clip(s)


def score_plain(f: Dict[str, float], text: str) -> float:
    """Plain text is the residual class: strong when no other class has convincing evidence,
    and when the text is informal (sentences starting in lower case)."""
    others = max(score_markdown(f, text), score_technical(f, text), score_narrative(f, text))
    informal = _clip(f["lower_start_ratio"] / 0.5)     # no capitalisation => chat / notes / transcripts
    return _clip(0.15 + 0.55 * (1.0 - others) + 0.30 * informal)


SCORERS: Dict[str, Callable[[Dict[str, float], str], float]] = {
    "markdown": score_markdown,
    "technical_documentation": score_technical,
    "narrative": score_narrative,
    "plain_text": score_plain,
}


def register_scorer(doc_type: str, scorer: Callable[[Dict[str, float], str], float]) -> None:
    """Register a scorer for a new document type (extensibility hook).

    ``scorer(features, text)`` must return a float in ``[0, 1]``. Pair it with
    ``controller.register_pipeline(doc_type, ...)`` so the controller knows how to chunk it.
    """
    if not callable(scorer):
        raise TypeError("scorer must be callable")
    SCORERS[doc_type] = scorer


def detect_with_scores(text: str) -> Dict[str, object]:
    """Classify ``text`` and explain the decision.

    Returns:
        ``{"type": str, "confidence": float, "margin": float, "scores": {type: prob},
        "raw_scores": {type: raw}, "features": {...}}``. ``confidence`` is the softmax
        probability of the winner, ``margin`` the gap to the runner-up. Empty text returns
        ``plain_text`` with confidence 0.0.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if not text.strip():
        return {"type": "plain_text", "confidence": 0.0, "margin": 0.0,
                "scores": {t: 0.0 for t in SCORERS}, "raw_scores": {t: 0.0 for t in SCORERS},
                "features": {}}
    feats = extract_features(text)
    raw = {name: float(fn(feats, text)) for name, fn in SCORERS.items()}
    exps = {k: math.exp(SOFTMAX_TEMPERATURE * v) for k, v in raw.items()}
    z = sum(exps.values())
    probs = {k: v / z for k, v in exps.items()}
    ranked: List = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top, runner = ranked[0], ranked[1] if len(ranked) > 1 else ("", 0.0)
    return {"type": top[0], "confidence": round(top[1], 4), "margin": round(top[1] - runner[1], 4),
            "scores": {k: round(v, 4) for k, v in probs.items()},
            "raw_scores": {k: round(v, 4) for k, v in raw.items()}, "features": feats}


def detect_document_type(text) -> str:
    """Classifies input text into one of:

    - ``'markdown'``
    - ``'technical_documentation'``
    - ``'narrative'``
    - ``'plain_text'``

    (plus any type added with :func:`register_scorer`). Use :func:`detect_with_scores` to also
    obtain the confidence and per-class scores.
    """
    return detect_with_scores(text)["type"]  # type: ignore[return-value]
