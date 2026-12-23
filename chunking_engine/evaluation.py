"""Chunk-quality evaluation framework.

Five quantitative dimensions (the brief asks for >= 3):

=====================  =====================================================================
size_consistency       mean / variance / std / coefficient of variation of chunk length, plus the share of
                       tiny "fragment" chunks (< 30 tokens)
token_compliance       % of chunks whose token count <= limit
redundancy             share of characters that appear in more than one chunk (needs offsets)
semantic_coherence     mean cosine similarity between consecutive sentences *inside* each chunk
context_preservation   % of chunk boundaries that fall on a sentence boundary (and, for structured
                       docs, on a heading boundary): "do chunks start/end where meaning does?"
=====================  =====================================================================

A weighted ``overall_score`` in [0, 1] summarises the dimensions so strategies can be ranked.
"""
from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .utils import cosine, embed_sentences, split_sentences, split_sentences_with_spans

Chunk = Dict[str, Any]
WEIGHTS = {"context_preservation": 0.30, "semantic_coherence": 0.20, "token_compliance": 0.20,
           "size_consistency": 0.15, "redundancy": 0.15}


MIN_USEFUL_TOKENS = 30   # below this a chunk is a "fragment" (too little context to embed well)


def _size_consistency(chunks: List[Chunk]) -> Dict[str, float]:
    words = [c["length"] for c in chunks]
    toks = [c["tokens"] for c in chunks]
    mean_w = statistics.fmean(words)
    std_w = statistics.pstdev(words) if len(words) > 1 else 0.0
    mean_t = statistics.fmean(toks)
    std_t = statistics.pstdev(toks) if len(toks) > 1 else 0.0
    return {"mean_words": round(mean_w, 2), "std_words": round(std_w, 2), "variance_words": round(std_w ** 2, 2),
            "mean_tokens": round(mean_t, 2), "std_tokens": round(std_t, 2),
            "min_tokens": min(toks), "max_tokens": max(toks),
            "cv_tokens": round(std_t / mean_t, 4) if mean_t else 0.0,
            "fragment_ratio": round(sum(t < MIN_USEFUL_TOKENS for t in toks) / len(toks), 4)}


def _redundancy(chunks: List[Chunk]) -> Dict[str, float]:
    """Fraction of covered characters that belong to >= 2 chunks, from start/end offsets."""
    spans = sorted((c["metadata"].get("start_char"), c["metadata"].get("end_char")) for c in chunks
                   if c["metadata"].get("start_char") is not None)
    if not spans:  # fallback: duplicated word 5-grams
        grams: Dict[tuple, int] = {}
        total = 0
        for c in chunks:
            w = c["chunk"].split()
            for i in range(max(len(w) - 4, 0)):
                grams[tuple(w[i:i + 5])] = grams.get(tuple(w[i:i + 5]), 0) + 1
                total += 1
        dup = sum(v - 1 for v in grams.values() if v > 1)
        return {"redundancy_ratio": round(dup / total, 4) if total else 0.0, "method": "5gram"}
    total = sum(max(e - s, 0) for s, e in spans)
    covered, last_end, overlapped = 0, None, 0
    for s, e in spans:
        if last_end is not None and s < last_end:
            overlapped += min(e, last_end) - s
        covered += e - s
        last_end = e if last_end is None else max(last_end, e)
    return {"redundancy_ratio": round(overlapped / total, 4) if total else 0.0, "method": "offsets"}


def _semantic_coherence(chunks: List[Chunk]) -> Dict[str, float]:
    """Mean cosine similarity of consecutive sentence embeddings within each chunk.

    Single-sentence chunks have no internal pair; they are skipped from the mean and counted in
    ``single_sentence_chunks`` (a perfectly "coherent" but possibly context-poor chunk).
    """
    per_chunk, single = [], 0
    for c in chunks:
        sents = split_sentences(c["chunk"])
        if len(sents) < 2:
            single += 1
            continue
        E = embed_sentences(sents)
        sims = [cosine(E[i], E[i + 1]) for i in range(len(sents) - 1)]
        per_chunk.append(float(np.mean(sims)))
    return {"mean_intra_chunk_similarity": round(float(np.mean(per_chunk)), 4) if per_chunk else 0.0,
            "single_sentence_chunks": single, "scored_chunks": len(per_chunk)}


def _context_preservation(chunks: List[Chunk], source: Optional[str]) -> Dict[str, float]:
    """Boundary alignment: a chunk 'preserves context' if it begins at a sentence start and ends at a
    sentence end. With ``source`` we compare offsets to the splitter's sentence spans (tolerance: whitespace);
    without it we fall back to terminal-punctuation / capitalisation checks."""
    if not chunks:
        return {"clean_start_ratio": 0.0, "clean_end_ratio": 0.0, "boundary_alignment": 0.0}
    good_s = good_e = 0
    if source is not None:
        sent = split_sentences_with_spans(source)
        starts = {s for _, s, _ in sent}
        ends = {e for _, _, e in sent}
        # headings & code lines are also acceptable boundaries: every line start/end
        line_starts, line_ends, p = set(), set(), 0
        for ln in source.split("\n"):
            if ln.strip():
                line_starts.add(p + (len(ln) - len(ln.lstrip())))
                line_ends.add(p + len(ln.rstrip()))
            p += len(ln) + 1
        for c in chunks:
            s, e = c["metadata"].get("start_char"), c["metadata"].get("end_char")
            if s is None:
                continue
            good_s += s in starts
            good_e += e in ends or (e in line_ends and c["chunk"].rstrip().endswith((".", "!", "?", "```", ":")))
    else:
        for c in chunks:
            t = c["chunk"].strip()
            good_s += t[:1].isupper() or t[:1] in "#-*`\"“(0123456789"
            good_e += t.endswith((".", "!", "?", "\"", "”", "```", ":"))
    n = len(chunks)
    return {"clean_start_ratio": round(good_s / n, 4), "clean_end_ratio": round(good_e / n, 4),
            "boundary_alignment": round((good_s + good_e) / (2 * n), 4)}


def _section_integrity(chunks: List[Chunk], source: Optional[str]) -> Optional[float]:
    """For documents with headings: share of chunks that do NOT straddle a heading boundary
    (a heading that starts strictly inside a chunk means two sections were glued together)."""
    if not source:
        return None
    import re
    heads, pos, fence = [], 0, False
    for ln in source.splitlines(keepends=True):
        if ln.lstrip().startswith(("```", "~~~")):
            fence = not fence
        elif not fence and re.match(r"^#{1,6}\s+\S", ln):
            heads.append(pos)
        pos += len(ln)
    if not heads:
        return None
    ok = 0
    for c in chunks:
        s0, e0 = c["metadata"].get("start_char", 0), c["metadata"].get("end_char", 0)
        ok += not any(s0 < h < e0 for h in heads)
    return round(ok / len(chunks), 4)


def evaluate_chunks(chunks, source_text: Optional[str] = None, token_limit: int = 160) -> dict:
    """Evaluates chunk quality across multiple dimensions.
    Returns a dictionary of metrics.

    Args:
        chunks: output of any strategy / :func:`chunk_document`.
        source_text: the original document (enables exact boundary-alignment scoring).
        token_limit: limit used for ``token_compliance``.

    Returns:
        ``{"n_chunks", "size_consistency": {...}, "token_compliance": {...}, "redundancy": {...},
        "semantic_coherence": {...}, "context_preservation": {...}, "overall_score": float}``
    """
    if not isinstance(chunks, (list, tuple)):
        raise TypeError("chunks must be a list of chunk dicts")
    if not chunks:
        return {"n_chunks": 0, "overall_score": 0.0}
    if any(not isinstance(c, dict) or "chunk" not in c for c in chunks):
        raise ValueError("every chunk must be a dict with a 'chunk' key (use the engine's output format)")
    sc = _size_consistency(list(chunks))
    ok = sum(c["tokens"] <= token_limit for c in chunks)
    tc = {"limit": token_limit, "compliant_chunks": ok, "compliance_pct": round(100.0 * ok / len(chunks), 2)}
    red = _redundancy(list(chunks))
    coh = _semantic_coherence(list(chunks))
    ctx = _context_preservation(list(chunks), source_text)
    si = _section_integrity(list(chunks), source_text)
    if si is not None:
        ctx["section_integrity"] = si
    # normalise each dimension to [0, 1] (higher is better)
    parts = {
        "context_preservation": ctx["boundary_alignment"] if si is None
        else 0.5 * ctx["boundary_alignment"] + 0.5 * si,
        "semantic_coherence": min(1.0, max(0.0, coh["mean_intra_chunk_similarity"] / 0.35)),
        "token_compliance": tc["compliance_pct"] / 100.0,
        "size_consistency": max(0.0, 1.0 - sc["cv_tokens"]) * (1.0 - sc["fragment_ratio"]),
        "redundancy": max(0.0, 1.0 - 2.0 * red["redundancy_ratio"]),
    }
    overall = sum(WEIGHTS[k] * v for k, v in parts.items())
    return {"n_chunks": len(chunks), "size_consistency": sc, "token_compliance": tc, "redundancy": red,
            "semantic_coherence": coh, "context_preservation": ctx,
            "normalised": {k: round(v, 4) for k, v in parts.items()}, "overall_score": round(overall, 4)}


def compare_strategies(text: str, pipelines: Sequence[str], config=None, token_limit: Optional[int] = None):
    """Run several pipelines on the same document and evaluate each one.

    Returns a list of ``{"pipeline", "n_chunks", "mean_tokens", ... "overall_score"}`` rows (flat, ready for
    a table / DataFrame) and the raw chunk lists keyed by pipeline name.
    """
    from .controller import ChunkConfig, chunk_with_pipeline  # local import: avoids a cycle
    cfg = config or ChunkConfig()
    limit = token_limit or cfg.max_tokens
    rows, outputs = [], {}
    for p in pipelines:
        ch = chunk_with_pipeline(text, p, cfg)
        outputs[p] = ch
        m = evaluate_chunks(ch, text, limit)
        rows.append({"pipeline": p, "n_chunks": m["n_chunks"],
                     "mean_tokens": m["size_consistency"]["mean_tokens"],
                     "std_tokens": m["size_consistency"]["std_tokens"],
                     "max_tokens": m["size_consistency"]["max_tokens"],
                     "token_compliance_pct": m["token_compliance"]["compliance_pct"],
                     "redundancy": m["redundancy"]["redundancy_ratio"],
                     "coherence": m["semantic_coherence"]["mean_intra_chunk_similarity"],
                     "fragment_ratio": m["size_consistency"]["fragment_ratio"],
                     "boundary_alignment": m["context_preservation"]["boundary_alignment"],
                     "section_integrity": m["context_preservation"].get("section_integrity"),
                     "overall_score": m["overall_score"]})
    return rows, outputs


# --------------------------------------------------------------------------- #
# Retrieval-readiness (task 6): "would a vector search return a self-contained answer?"
# --------------------------------------------------------------------------- #
def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def retrieval_hit_rate(chunks, qa_pairs: Sequence[Dict[str, str]], k: int = 3) -> Dict[str, float]:
    """Quantify retrieval readiness with a tiny gold set.

    For each ``{"question", "answer"}`` pair the question is embedded, the ``k`` most similar chunks are
    retrieved by cosine similarity, and the query is a **hit** only if one of them contains the *whole*
    answer sentence. A chunker that cuts the answer in two can never score a hit, whatever the retriever.

    Returns ``{"hit_rate@k", "mrr", "answer_integrity", "n_questions"}`` where ``answer_integrity`` is the share
    of answers that survive intact in at least one chunk (retriever-independent upper bound).
    """
    from .utils import embed_text
    if not chunks or not qa_pairs:
        return {"hit_rate@k": 0.0, "mrr": 0.0, "answer_integrity": 0.0, "n_questions": len(qa_pairs or [])}
    texts = [_norm(c["chunk"]) for c in chunks]
    E = np.vstack([embed_text(c["chunk"]) for c in chunks])
    hits, rr, intact = 0, 0.0, 0
    for qa in qa_pairs:
        ans = _norm(qa["answer"])
        holders = {i for i, t in enumerate(texts) if ans in t}
        intact += bool(holders)
        order = np.argsort(-(E @ embed_text(qa["question"])))
        top = list(order[:k])
        if any(i in holders for i in top):
            hits += 1
        for rank, i in enumerate(order, 1):
            if i in holders:
                rr += 1.0 / rank
                break
    n = len(qa_pairs)
    return {"hit_rate@k": round(hits / n, 4), "mrr": round(rr / n, 4),
            "answer_integrity": round(intact / n, 4), "n_questions": n}
