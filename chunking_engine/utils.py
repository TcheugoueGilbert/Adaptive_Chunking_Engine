"""Shared helpers: tokenisation, sentence splitting, lightweight embeddings.

Everything here is dependency-light (NumPy only) so the engine runs offline.
Optional upgrades (``tiktoken``, ``sentence-transformers``) are used
automatically when enabled through environment variables.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import List, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Tokenisation
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_tiktoken_enc = None
if os.getenv("CHUNKING_USE_TIKTOKEN") == "1":  # opt-in: needs network for the vocab
    try:  # pragma: no cover - optional dependency
        import tiktoken
        _tiktoken_enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _tiktoken_enc = None


def token_spans(text: str) -> List[Tuple[int, int]]:
    """Return ``(start, end)`` character spans of every lexical token.

    A token is a word (``\\w+``) or a single punctuation character. This is a
    deterministic, offline approximation of a BPE tokenizer. It usually
    *under*-counts versus GPT-style tokenizers, which is why the controller
    leaves a safety margin below the hard token limit.
    """
    return [m.span() for m in _TOKEN_RE.finditer(text)]


def count_tokens(text: str) -> int:
    """Count tokens in ``text`` (tiktoken if enabled, otherwise regex tokens)."""
    if _tiktoken_enc is not None:  # pragma: no cover
        return len(_tiktoken_enc.encode(text))
    return len(_TOKEN_RE.findall(text))


def count_words(text: str) -> int:
    """Count whitespace-separated words."""
    return len(text.split())


# --------------------------------------------------------------------------- #
# Sentence splitting
# --------------------------------------------------------------------------- #
_ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e",
           "fig", "no", "inc", "ltd", "st", "approx"}
_SENT_END = re.compile(r"([.!?]+[\"')\]]*)(\s+)")


def split_sentences_with_spans(text: str) -> List[Tuple[str, int, int]]:
    """Split text into sentences, returning ``(sentence, start, end)`` triples.

    Rule-based: break after ``. ! ?`` followed by whitespace unless the previous
    word is a known abbreviation or a capital initial ("J. Smith"). Line breaks
    always end a sentence, so headings and list items are never glued together.
    ``start``/``end`` are character offsets into the original ``text``.
    """
    spans: List[Tuple[str, int, int]] = []
    if not text or not text.strip():
        return spans
    for block in re.finditer(r"[^\n]+", text):
        line, base, lpos = block.group(0), block.start(), 0
        if not line.strip():
            continue
        for m in _SENT_END.finditer(line):
            end = m.end(1)
            head = line[lpos:end]
            words = re.findall(r"([A-Za-z.]+)[.!?]+[\"')\]]*$", head)
            last = words[-1].lower().rstrip(".") if words else ""
            if last in _ABBREV or re.search(r"\b[A-Z]\.$", head):
                continue
            _push(spans, text, base + lpos, base + end)
            lpos = m.end()
        _push(spans, text, base + lpos, base + len(line))
    return spans


def _push(spans, text, start, end):
    seg = text[start:end]
    stripped = seg.strip()
    if not stripped:
        return
    lead = len(seg) - len(seg.lstrip())
    spans.append((stripped, start + lead, start + lead + len(stripped)))


def split_sentences(text: str) -> List[str]:
    """Split ``text`` into a list of sentence strings."""
    return [s for s, _, _ in split_sentences_with_spans(text)]


# --------------------------------------------------------------------------- #
# Embeddings (offline hashing embeddings, optional sentence-transformers)
# --------------------------------------------------------------------------- #
EMBED_DIM = 384
_STOP = set("""a an the and or but if then of to in on at by for with from as is are was were be been being it its this
that these those he she they we you i his her their our your my me him them us not no so than too very can will would
should could do does did has have had which who whom what when where while about into over under again further once
just also only own same such both each few more most other some any all""".split())
_st_model = None


def _hash_idx(token: str, salt: str = "") -> Tuple[int, int]:
    h = hashlib.md5((salt + token).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % EMBED_DIM, (1 if h[4] % 2 == 0 else -1)


def embed_text(text: str) -> np.ndarray:
    """Embed one sentence as an L2-normalised vector.

    Default backend: signed feature hashing of lower-cased content words, 4-char
    stems and word bigrams. Deterministic, no model download, and gives sensible
    *relative* similarities (shared vocabulary => high cosine). Set
    ``CHUNKING_USE_ST=1`` to use ``sentence-transformers`` (all-MiniLM-L6-v2).
    """
    global _st_model
    if os.getenv("CHUNKING_USE_ST") == "1":  # pragma: no cover
        try:
            if _st_model is None:
                from sentence_transformers import SentenceTransformer
                _st_model = SentenceTransformer("all-MiniLM-L6-v2")
            v = np.asarray(_st_model.encode(text), dtype=float)
            return v / (np.linalg.norm(v) or 1.0)
        except Exception:
            pass
    words = [w for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in _STOP and len(w) > 1]
    vec = np.zeros(EMBED_DIM, dtype=float)
    for w in words:
        i, s = _hash_idx(w)
        vec[i] += s
        if len(w) > 4:  # crude stem so "retrieval"/"retrieve" share mass
            i2, s2 = _hash_idx(w[:4], "stem:")
            vec[i2] += 0.6 * s2
    for a, b in zip(words, words[1:]):
        i, s = _hash_idx(a + "_" + b, "bi:")
        vec[i] += 0.5 * s
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def embed_sentences(sentences: Sequence[str]) -> np.ndarray:
    """Embed many sentences; returns an ``(n, EMBED_DIM)`` array."""
    if not len(sentences):
        return np.zeros((0, EMBED_DIM))
    return np.vstack([embed_text(s) for s in sentences])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors (0.0 if either is a zero vector)."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
