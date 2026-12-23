"""Strategy selection and orchestration.

A *pipeline* is a ``"+"``-joined chain of **stages**, e.g. ``"structure+sentence+token"``.
Each stage is a function ``(chunks, text, cfg) -> chunks`` that refines the output of the
previous one, which is how single strategies are composed into hybrid strategies.

Adding behaviour never requires editing existing logic:

* new strategy  -> :func:`register_stage`
* new pipeline  -> just write a new chain string (stages are looked up by name)
* new doc type  -> :func:`register_pipeline` (+ ``detector.register_scorer``)
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional

from . import strategies as S
from .detector import detect_with_scores
from .utils import embed_sentences

Chunk = Dict[str, Any]
Stage = Callable[[List[Chunk], str, "ChunkConfig"], List[Chunk]]


@dataclass
class ChunkConfig:
    """Tunable parameters shared by all pipelines."""
    max_tokens: int = 160            # hard token ceiling enforced by the final "token" stage
    max_words: int = 100             # word budget for sentence packing / semantic cap
    min_tokens: int = 60             # chunks below this are merged with a neighbour ("merge" stage)
    sentence_overlap: int = 1        # sentences repeated between chunks in the "sentence_overlap" stage
    token_overlap: int = 0           # overlap used when the token stage must split a chunk
    window_chars: int = 700          # window for the "overlap" stage
    window_overlap: int = 120        # overlap (chars) for the "overlap" stage
    fixed_chars: int = 700           # block size for the "fixed" stage
    semantic_threshold: float = 0.05 # centroid-similarity cut-off for the "semantic" stage
    low_confidence: float = 0.55     # below this detection confidence the safe fallback is used
    fallback_pipeline: str = "sentence+token"


# --------------------------------------------------------------------------- #
# Stage machinery
# --------------------------------------------------------------------------- #
_INHERIT_SKIP = {"start_char", "end_char", "chunk_index", "n_sentences", "n_paragraphs", "oversized",
                 "mean_boundary_sim", "threshold", "overlap_chars", "overlap_tokens", "token_split",
                 "parent_index", "merged_from"}


def _refine(chunks: List[Chunk], fn: Callable[[Chunk], List[Chunk]]) -> List[Chunk]:
    """Apply ``fn`` to every chunk and let children inherit structural metadata (section_path...)."""
    out: List[Chunk] = []
    for parent in chunks:
        inherited = {k: v for k, v in parent["metadata"].items() if k not in _INHERIT_SKIP}
        for child in fn(parent):
            child["metadata"] = {**inherited, **child["metadata"]}
            out.append(child)
    return out


def _stage_structure(chunks, text, cfg):
    return _refine(chunks, lambda p: S.structure_chunk(p["chunk"], base_offset=p["metadata"]["start_char"]))


def _stage_fixed(chunks, text, cfg):
    return _refine(chunks, lambda p: S.fixed_size_chunk(p["chunk"], cfg.fixed_chars,
                                                         base_offset=p["metadata"]["start_char"]))


def _stage_overlap(chunks, text, cfg):
    return _refine(chunks, lambda p: S.chunk_with_overlap(p["chunk"], cfg.window_chars, cfg.window_overlap,
                                                           base_offset=p["metadata"]["start_char"]))


def _stage_sentence(chunks, text, cfg):
    def f(p):
        sents, spans = S.sentences_of(p["chunk"])
        return S.sentence_chunker(sents, cfg.max_words, spans=spans, source=p["chunk"],
                                  base_offset=p["metadata"]["start_char"])
    return _refine(chunks, f)


def _stage_sentence_overlap(chunks, text, cfg):
    def f(p):
        sents, spans = S.sentences_of(p["chunk"])
        return S.sentence_chunker(sents, cfg.max_words, spans=spans, source=p["chunk"],
                                  base_offset=p["metadata"]["start_char"],
                                  overlap_sentences=cfg.sentence_overlap)
    return _refine(chunks, f)


def _stage_semantic(chunks, text, cfg):
    def f(p):
        sents, spans = S.sentences_of(p["chunk"])
        if not sents:
            return []
        return S.semantic_chunk(sents, embed_sentences(sents), cfg.semantic_threshold,
                                max_words=cfg.max_words, spans=spans, source=p["chunk"],
                                base_offset=p["metadata"]["start_char"])
    return _refine(chunks, f)


def _stage_paragraph(chunks, text, cfg):
    return _refine(chunks, lambda p: S.paragraph_chunk(p["chunk"], cfg.max_words,
                                                        base_offset=p["metadata"]["start_char"]))


def _stage_merge(chunks, text, cfg):
    """Merge undersized chunks into a neighbour of the same section, never above the token budget.

    Forward pass: a chunk keeps absorbing its successors while it is still smaller than ``min_tokens``.
    Tail pass: a final undersized chunk is folded into its predecessor if it fits.
    """
    def same(a, b):
        return a["metadata"].get("section_path") == b["metadata"].get("section_path")

    def join(a, b):
        s0, e0 = a["metadata"]["start_char"], b["metadata"]["end_char"]
        md = {k: v for k, v in a["metadata"].items() if k not in ("start_char", "end_char")}
        md["merged_from"] = md.get("merged_from", 1) + b["metadata"].get("merged_from", 1)
        return S.make_chunk(text[s0:e0], a["strategy"], s0, e0, **md)

    def fits(a, b):
        t = text[a["metadata"]["start_char"]:b["metadata"]["end_char"]]
        return S.count_tokens(t) <= cfg.max_tokens

    out: List[Chunk] = []
    for c in chunks:
        if out and out[-1]["tokens"] < cfg.min_tokens and same(out[-1], c) and fits(out[-1], c):
            out[-1] = join(out[-1], c)
        else:
            out.append(c)
    if len(out) > 1 and out[-1]["tokens"] < cfg.min_tokens and same(out[-2], out[-1]) and fits(out[-2], out[-1]):
        out[-2:] = [join(out[-2], out[-1])]
    return S._index(out)


def _stage_token(chunks, text, cfg):
    return S.enforce_token_limit(chunks, cfg.max_tokens, cfg.token_overlap)


STAGES: Dict[str, Stage] = {
    "structure": _stage_structure, "fixed": _stage_fixed, "overlap": _stage_overlap,
    "sentence": _stage_sentence, "sentence_overlap": _stage_sentence_overlap, "semantic": _stage_semantic, "paragraph": _stage_paragraph,
    "merge": _stage_merge, "token": _stage_token,
}


def register_stage(name: str, fn: Stage) -> None:
    """Register a custom stage usable in any pipeline string (extensibility hook)."""
    if "+" in name or not name:
        raise ValueError("stage name must be non-empty and must not contain '+'")
    STAGES[name] = fn


# --------------------------------------------------------------------------- #
# Document type -> pipeline mapping (the *design decision*; justified in the report)
# --------------------------------------------------------------------------- #
PIPELINES: Dict[str, str] = {
    "markdown": "structure+sentence+token",            # respect headings, pack sentences, cap tokens
    "technical_documentation": "sentence+token",       # keep procedures/sentences whole, hard token cap
    "narrative": "semantic+merge+token",               # follow topic shifts, avoid tiny fragments
    "plain_text": "sentence_overlap+token",            # no structure: sentence-aligned overlap protects facts
}


def register_pipeline(doc_type: str, pipeline: str) -> None:
    """Map a (new) document type to a pipeline string such as ``"paragraph+token"``.

    Raises:
        ValueError: if the pipeline references an unknown stage.
    """
    _parse(pipeline)
    PIPELINES[doc_type] = pipeline


def _parse(pipeline: str) -> List[str]:
    names = [p.strip() for p in pipeline.split("+") if p.strip()]
    if not names:
        raise ValueError("pipeline must contain at least one stage")
    unknown = [n for n in names if n not in STAGES]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; available: {sorted(STAGES)}")
    return names


# --------------------------------------------------------------------------- #
# Running pipelines
# --------------------------------------------------------------------------- #
def chunk_with_pipeline(text: str, pipeline: str, config: Optional[ChunkConfig] = None) -> List[Chunk]:
    """Run an explicit pipeline (e.g. ``"semantic+token"``) without document-type detection.

    Used by :func:`chunk_document` and by the experiments to compare single vs hybrid strategies.
    Every returned chunk is labelled with the full chain: ``strategy == "semantic + token"``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    cfg = config or ChunkConfig()
    stages = _parse(pipeline)
    if not text.strip():
        return []
    chunks: List[Chunk] = [S.make_chunk(text, "raw", 0, len(text), chunk_index=0)]
    for name in stages:
        chunks = STAGES[name](chunks, text, cfg)
    label = " + ".join(stages)
    for i, c in enumerate(chunks):
        c["strategy"] = label
        c["metadata"]["chunk_index"] = i
        c["metadata"]["strategy_chain"] = list(stages)
    return chunks


def chunk_document_with_report(text: str, config: Optional[ChunkConfig] = None,
                               doc_id: str = "doc") -> Dict[str, Any]:
    """Detect -> select -> chunk, returning chunks *and* the decision trail.

    Returns a dict with keys ``chunks``, ``detection`` (type, confidence, margin, scores),
    ``pipeline`` (the chain actually used), ``fallback_used`` (bool) and ``config``.

    Low-confidence handling: if the winner's confidence is below ``config.low_confidence`` or the
    detected type has no registered pipeline, the *safe fallback* (``sentence+token``) is used. It
    is deliberately conservative - it never cuts a sentence, never exceeds the token limit and does
    not rely on structure that might not exist.
    """
    cfg = config or ChunkConfig()
    det = detect_with_scores(text)
    doc_type = det["type"]
    fallback = False
    pipeline = PIPELINES.get(doc_type)  # type: ignore[arg-type]
    if pipeline is None or float(det["confidence"]) < cfg.low_confidence:
        pipeline, fallback = cfg.fallback_pipeline, True
    chunks = chunk_with_pipeline(text, pipeline, cfg)
    n = len(chunks)
    for c in chunks:
        c["metadata"].update({"doc_id": doc_id, "chunk_id": f"{doc_id}-{c['metadata']['chunk_index']:04d}",
                              "n_chunks": n, "doc_type": doc_type,
                              "detection_confidence": det["confidence"], "fallback": fallback})
    return {"chunks": chunks,
            "detection": {k: det[k] for k in ("type", "confidence", "margin", "scores")},
            "pipeline": pipeline, "fallback_used": fallback, "config": asdict(cfg)}


def chunk_document(text, config: Optional[ChunkConfig] = None, doc_id: str = "doc") -> list:
    """Detects document type, selects the appropriate chunking strategy,
    and returns the chunked output.

    Each element is ``{"chunk", "strategy", "length", "tokens", "metadata"}``; metadata carries
    traceability fields (``doc_id``, ``chunk_id``, ``start_char``, ``end_char``, ``doc_type``,
    ``detection_confidence``, ``section_path`` for structured docs, ...).
    Use :func:`chunk_document_with_report` to also get the detection details.
    """
    return chunk_document_with_report(text, config, doc_id)["chunks"]
