"""Core chunking strategy implementations.

Every public function:

* is **stateless and independently callable** (no hidden globals),
* validates its inputs and raises ``TypeError`` / ``ValueError`` with a clear message,
* returns ``List[Chunk]`` where each chunk is the same dict shape::

      {
        "chunk":    "text of the chunk",
        "strategy": "fixed",            # label of the strategy that produced it
        "length":   78,                 # number of words
        "tokens":   120,                # number of tokens (see utils.count_tokens)
        "metadata": {"start_char": 0, "end_char": 412, "chunk_index": 0, ...}
      }

``start_char`` / ``end_char`` are offsets in the *original* document, which is what
makes every chunk traceable back to its source (``base_offset`` is used by the
hybrid pipelines to keep offsets absolute).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .utils import (count_tokens, count_words, cosine, embed_sentences,
                    split_sentences_with_spans, token_spans)

Chunk = Dict[str, Any]


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def make_chunk(text: str, strategy: str, start: int, end: int, **meta: Any) -> Chunk:
    """Build a chunk dict in the engine's canonical output format."""
    md: Dict[str, Any] = {"start_char": start, "end_char": end}
    md.update(meta)
    return {"chunk": text, "strategy": strategy, "length": count_words(text),
            "tokens": count_tokens(text), "metadata": md}


def _check_text(text: Any) -> None:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")


def _check_pos_int(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")


def _check_overlap(overlap: Any, size: int, size_name: str) -> None:
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise TypeError(f"overlap must be an int, got {type(overlap).__name__}")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= size:
        raise ValueError(f"overlap ({overlap}) must be smaller than {size_name} ({size})")


def _index(chunks: List[Chunk]) -> List[Chunk]:
    for i, c in enumerate(chunks):
        c["metadata"]["chunk_index"] = i
    return chunks


# --------------------------------------------------------------------------- #
# 1. Fixed-size (characters)
# --------------------------------------------------------------------------- #
def fixed_size_chunk(text: str, chunk_size: int, *, base_offset: int = 0) -> List[Chunk]:
    """Split ``text`` into consecutive, non-overlapping blocks of ``chunk_size`` characters.

    The baseline strategy: fast and perfectly predictable, but blind to meaning -
    blocks may start or end in the middle of a word or sentence.

    Args:
        text: Document text.
        chunk_size: Maximum characters per chunk (> 0).
        base_offset: Offset added to ``start_char``/``end_char`` (used by pipelines).

    Returns:
        List of chunks. Empty/whitespace-only text returns ``[]``. If ``chunk_size``
        >= ``len(text)`` a single chunk with the whole text is returned.
        Whitespace-only blocks are dropped.

    Raises:
        TypeError / ValueError: invalid ``text`` or ``chunk_size``.
    """
    _check_text(text)
    _check_pos_int(chunk_size, "chunk_size")
    if not text.strip():
        return []
    out = []
    for s in range(0, len(text), chunk_size):
        piece = text[s:s + chunk_size]
        if piece.strip():
            out.append(make_chunk(piece, "fixed", base_offset + s, base_offset + s + len(piece)))
    return _index(out)


# --------------------------------------------------------------------------- #
# 2. Fixed-size with overlap (characters)
# --------------------------------------------------------------------------- #
def chunk_with_overlap(text: str, size: int, overlap: int, *, respect_words: bool = True,
                       base_offset: int = 0) -> List[Chunk]:
    """Sliding window of ``size`` characters, each window sharing ``overlap`` characters
    with the previous one.

    Overlap protects facts that straddle a boundary: both neighbours contain them.
    The price is redundancy (duplicate storage and duplicate retrieval hits).

    Args:
        text: Document text.
        size: Window size in characters (> 0).
        overlap: Characters shared between consecutive windows, ``0 <= overlap < size``.
        respect_words: If True, window ends/starts are nudged to the nearest whitespace
            (at most 20% of ``size``) so words are never cut in half.
        base_offset: Offset added to the reported character positions.

    Returns:
        List of chunks (empty for empty text; single chunk if ``size >= len(text)``).
    """
    _check_text(text)
    _check_pos_int(size, "size")
    _check_overlap(overlap, size, "size")
    n = len(text)
    if not text.strip():
        return []
    out, start = [], 0
    slack = max(1, int(size * 0.2))
    while start < n:
        end = min(start + size, n)
        if respect_words and end < n:
            cut = text.rfind(" ", max(start + 1, end - slack), end)
            if cut > start:
                end = cut
        piece = text[start:end]
        if piece.strip():
            out.append(make_chunk(piece, "overlap", base_offset + start, base_offset + end,
                                  overlap_chars=overlap))
        if end >= n:
            break
        nxt = end - overlap
        if respect_words and overlap:
            ws = text.find(" ", nxt, end)  # advance to the next word start
            if ws != -1:
                nxt = ws + 1
        start = max(nxt, start + 1)
    return _index(out)


# --------------------------------------------------------------------------- #
# 3. Sentence-packing
# --------------------------------------------------------------------------- #
def sentence_chunker(sentences: Sequence[str], max_words: int, *,
                     spans: Optional[Sequence[Tuple[int, int]]] = None,
                     source: Optional[str] = None, base_offset: int = 0,
                     overlap_sentences: int = 0) -> List[Chunk]:
    """Greedily pack whole sentences into chunks of at most ``max_words`` words.

    Sentences are never split, so chunks always end on a sentence boundary. A single
    sentence longer than ``max_words`` becomes its own (oversized) chunk, flagged with
    ``metadata["oversized"] = True`` - downstream token enforcement can split it.

    Args:
        sentences: Pre-split sentences (strings).
        max_words: Word budget per chunk (> 0).
        spans: Optional ``(start, end)`` offset of each sentence inside ``source``.
        source: Text the spans refer to. When provided, chunk text is sliced from it so
            original whitespace/newlines are preserved; otherwise sentences are joined
            with a single space.
        base_offset: Offset added to reported positions.
        overlap_sentences: Number of trailing sentences repeated at the start of the next chunk
            (sentence-aligned overlap: keeps the benefit of overlap without cutting sentences).

    Raises:
        ValueError: ``spans`` length differs from ``sentences``.
    """
    if isinstance(sentences, str):
        raise TypeError("sentences must be a sequence of str, not a single str")
    _check_pos_int(max_words, "max_words")
    sents = [s for s in sentences]
    if any(not isinstance(s, str) for s in sents):
        raise TypeError("every sentence must be a str")
    if spans is not None and len(spans) != len(sents):
        raise ValueError("spans and sentences must have the same length")
    keep = [i for i, s in enumerate(sents) if s.strip()]
    if not keep:
        return []

    out: List[Chunk] = []
    group: List[int] = []
    words = 0

    def flush():
        nonlocal group, words
        if not group:
            return
        if spans is not None and source is not None:
            s0, e0 = spans[group[0]][0], spans[group[-1]][1]
            txt, start, end = source[s0:e0], base_offset + s0, base_offset + e0
        else:
            txt = " ".join(sents[i].strip() for i in group)
            start = base_offset + (spans[group[0]][0] if spans else 0)
            end = base_offset + (spans[group[-1]][1] if spans else len(txt))
        out.append(make_chunk(txt, "sentence", start, end, n_sentences=len(group),
                              oversized=count_words(txt) > max_words))
        group, words = [], 0

    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")
    for i in keep:
        w = count_words(sents[i])
        if group and words + w > max_words:
            carry = group[-overlap_sentences:] if overlap_sentences else []
            flush()
            carry = [c for c in carry if count_words(sents[c]) + w <= max_words]
            group = list(carry)
            words = sum(count_words(sents[c]) for c in carry)
        group.append(i)
        words += w
    flush()
    return _index(out)


# --------------------------------------------------------------------------- #
# 4. Token-window
# --------------------------------------------------------------------------- #
def token_chunk(text: str, chunk_size: int, overlap: int = 0, *, base_offset: int = 0) -> List[Chunk]:
    """Split ``text`` into windows of at most ``chunk_size`` tokens with ``overlap`` shared tokens.

    Guarantees a hard upper bound on tokens - the property embedding models and LLM
    context windows care about. Chunk text is sliced from the original string, so
    spacing and punctuation are preserved exactly.

    Args:
        text: Document text.
        chunk_size: Maximum tokens per chunk (> 0).
        overlap: Tokens shared by consecutive chunks, ``0 <= overlap < chunk_size``.
        base_offset: Offset added to reported positions.
    """
    _check_text(text)
    _check_pos_int(chunk_size, "chunk_size")
    _check_overlap(overlap, chunk_size, "chunk_size")
    spans = token_spans(text)
    if not spans:
        return []
    out, i, step = [], 0, chunk_size - overlap
    while i < len(spans):
        j = min(i + chunk_size, len(spans))
        s, e = spans[i][0], spans[j - 1][1]
        out.append(make_chunk(text[s:e], "token", base_offset + s, base_offset + e,
                              overlap_tokens=overlap))
        if j >= len(spans):
            break
        i += step
    return _index(out)


# --------------------------------------------------------------------------- #
# 5. Semantic
# --------------------------------------------------------------------------- #
def semantic_chunk(sentences: Sequence[str], embeddings: Optional[np.ndarray] = None,
                   threshold: float = 0.2, *, max_words: Optional[int] = None,
                   spans: Optional[Sequence[Tuple[int, int]]] = None,
                   source: Optional[str] = None, base_offset: int = 0) -> List[Chunk]:
    """Group consecutive sentences while they stay on topic; cut when the topic drifts.

    A new sentence joins the current chunk if its cosine similarity to the chunk's
    *centroid* (mean sentence embedding) is >= ``threshold``; otherwise a new chunk starts.
    The centroid comparison is more stable than comparing neighbouring sentences only.

    Args:
        sentences: Sentences in reading order.
        embeddings: ``(n_sentences, dim)`` array. If None, offline hashing embeddings are used.
        threshold: Similarity cut-off in ``[-1, 1]``. Higher => more, smaller chunks.
        max_words: Optional hard cap on chunk size in words (forces a cut).
        spans / source / base_offset: see :func:`sentence_chunker`.

    Raises:
        ValueError: embeddings/sentences length mismatch or threshold out of range.
    """
    if isinstance(sentences, str):
        raise TypeError("sentences must be a sequence of str, not a single str")
    if not -1.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be within [-1, 1]")
    if max_words is not None:
        _check_pos_int(max_words, "max_words")
    sents = list(sentences)
    keep = [i for i, s in enumerate(sents) if isinstance(s, str) and s.strip()]
    if not keep:
        return []
    if embeddings is None:
        embeddings = embed_sentences(sents)
    embeddings = np.asarray(embeddings, dtype=float)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(sents):
        raise ValueError("embeddings must be a 2-D array with one row per sentence")
    if spans is not None and len(spans) != len(sents):
        raise ValueError("spans and sentences must have the same length")

    out: List[Chunk] = []
    group: List[int] = []
    centroid = None
    words = 0
    sims: List[float] = []

    def flush():
        nonlocal group, centroid, words, sims
        if not group:
            return
        if spans is not None and source is not None:
            s0, e0 = spans[group[0]][0], spans[group[-1]][1]
            txt, start, end = source[s0:e0], base_offset + s0, base_offset + e0
        else:
            txt = " ".join(sents[i].strip() for i in group)
            start = base_offset + (spans[group[0]][0] if spans else 0)
            end = base_offset + (spans[group[-1]][1] if spans else len(txt))
        out.append(make_chunk(txt, "semantic", start, end, n_sentences=len(group),
                              threshold=threshold,
                              mean_boundary_sim=round(float(np.mean(sims)), 4) if sims else None))
        group, centroid, words, sims = [], None, 0, []

    for i in keep:
        w = count_words(sents[i])
        if group:
            sim = cosine(centroid / len(group), embeddings[i])
            too_big = max_words is not None and words + w > max_words
            if sim < threshold or too_big:
                flush()
            else:
                sims.append(sim)
        centroid = embeddings[i].copy() if not group else centroid + embeddings[i]
        group.append(i)
        words += w
    flush()
    return _index(out)


# --------------------------------------------------------------------------- #
# Extra strategies (beyond the 5 required)
# --------------------------------------------------------------------------- #
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_HTML_HEADING = re.compile(r"^\s*<h([1-6])[^>]*>(.*?)</h[1-6]>\s*$", re.I)
_FENCE = re.compile(r"^\s*(```|~~~)")


def structure_chunk(text: str, *, base_offset: int = 0) -> List[Chunk]:
    """Structure-aware chunking: one chunk per heading section (Markdown ``#`` or HTML ``<hN>``).

    * Fenced code blocks are respected - a ``#`` comment inside a code fence is *not* a heading.
    * Text before the first heading becomes a chunk with ``section_path = []``.
    * ``metadata["section_path"]`` holds the heading breadcrumb (e.g. ``["Install", "Docker"]``),
      a cheap but powerful retrieval signal.
    * A document without headings degrades gracefully to :func:`paragraph_chunk`.
    """
    _check_text(text)
    if not text.strip():
        return []
    lines = text.splitlines(keepends=True)
    heads: List[Tuple[int, int, str]] = []  # (char_offset, level, title)
    pos, in_fence = 0, False
    for ln in lines:
        if _FENCE.match(ln):
            in_fence = not in_fence
        elif not in_fence:
            m = _MD_HEADING.match(ln.rstrip("\n"))
            h = _HTML_HEADING.match(ln.rstrip("\n"))
            if m:
                heads.append((pos, len(m.group(1)), m.group(2)))
            elif h:
                heads.append((pos, int(h.group(1)), re.sub(r"<[^>]+>", "", h.group(2)).strip()))
        pos += len(ln)
    if not heads:
        return paragraph_chunk(text, max_words=10 ** 9, base_offset=base_offset)

    bounds = [0] + [h[0] for h in heads if h[0] > 0] + [len(text)]
    bounds = sorted(set(bounds))
    out: List[Chunk] = []
    stack: List[Tuple[int, str]] = []
    head_by_pos = {h[0]: h for h in heads}
    for a, b in zip(bounds, bounds[1:]):
        if a in head_by_pos:
            _, lvl, title = head_by_pos[a]
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, title))
        piece = text[a:b].rstrip()
        if piece.strip():
            out.append(make_chunk(piece, "structure", base_offset + a, base_offset + a + len(piece),
                                  section_path=[t for _, t in stack],
                                  heading_level=stack[-1][0] if a in head_by_pos else 0))
    return _index(out)


def paragraph_chunk(text: str, max_words: int = 120, *, base_offset: int = 0) -> List[Chunk]:
    """Pack whole paragraphs (blank-line separated) into chunks of at most ``max_words`` words.

    A paragraph longer than ``max_words`` is kept intact and flagged ``oversized``.
    """
    _check_text(text)
    _check_pos_int(max_words, "max_words")
    paras = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S(?:.|\n(?!\s*\n))*", text)]
    out, group, words = [], [], 0

    def flush():
        nonlocal group, words
        if group:
            s, e = group[0][1], group[-1][2]
            out.append(make_chunk(text[s:e], "paragraph", base_offset + s, base_offset + e,
                                  n_paragraphs=len(group), oversized=words > max_words))
            group, words = [], 0

    for p in paras:
        w = count_words(p[0])
        if group and words + w > max_words:
            flush()
        group.append(p)
        words += w
    flush()
    return _index(out)


# --------------------------------------------------------------------------- #
# Convenience: split text into sentences + spans (used by pipelines)
# --------------------------------------------------------------------------- #
def sentences_of(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    """Return ``(sentences, spans)`` for ``text`` using the engine's sentence splitter."""
    trip = split_sentences_with_spans(text)
    return [t[0] for t in trip], [(t[1], t[2]) for t in trip]


def enforce_token_limit(chunks: List[Chunk], max_tokens: int, overlap: int = 0) -> List[Chunk]:
    """Split any chunk above ``max_tokens`` with :func:`token_chunk`; leave the others untouched.

    Parent metadata is inherited and ``metadata["token_split"] = True`` / ``parent_index`` record
    the lineage. Used as the final normalisation layer of every hybrid pipeline.
    """
    _check_pos_int(max_tokens, "max_tokens")
    out: List[Chunk] = []
    for c in chunks:
        if c["tokens"] <= max_tokens:
            out.append(c)
            continue
        parent = c["metadata"]
        parts = token_chunk(c["chunk"], max_tokens, overlap, base_offset=parent["start_char"])
        for p in parts:
            md = {k: v for k, v in parent.items() if k not in ("start_char", "end_char", "chunk_index")}
            md.update({"start_char": p["metadata"]["start_char"], "end_char": p["metadata"]["end_char"],
                       "token_split": True, "parent_index": parent.get("chunk_index"),
                       "oversized": False})
            p["metadata"], p["strategy"] = md, c["strategy"]
            out.append(p)
    return _index(out)
