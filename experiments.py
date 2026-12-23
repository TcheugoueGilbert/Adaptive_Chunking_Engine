"""Experiments for the adaptive chunking engine (tasks 2, 4, 5, 6 of the brief).

Everything here is pure computation returning plain Python structures; ``main.py`` handles printing and
file output, ``reporting.py`` handles figures and the dashboard.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

from chunking_engine import (ChunkConfig, chunk_document, detect_with_scores, evaluate_chunks)
from chunking_engine.controller import chunk_document_with_report, chunk_with_pipeline
from chunking_engine.evaluation import compare_strategies, retrieval_hit_rate

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

#: document -> (human label, expected detector label)
DOCUMENTS: Dict[str, Tuple[str, str]] = {
    "markdown_readme.md": ("Markdown README", "markdown"),
    "mixed_document.md": ("Mixed report (Markdown + prose + code)", "markdown"),
    "technical_rag_explainer.txt": ("Technical explainer (RAG)", "technical_documentation"),
    "blog_mixed_opinion.txt": ("Blog / opinion article", "narrative"),
    "narrative_story.txt": ("Short story", "narrative"),
    "plain_meeting_notes.txt": ("Informal meeting notes", "plain_text"),
}
SINGLE = ["fixed", "overlap", "token", "sentence", "semantic", "structure"]
HYBRID = ["structure+sentence+token", "sentence+token", "semantic+merge+token", "sentence_overlap+token"]
#: hybrid -> the single strategy it extends (used for the "does layering help?" comparison)
PAIRS = {"structure+sentence+token": "sentence", "semantic+merge+token": "semantic",
         "sentence_overlap+token": "overlap", "sentence+token": "fixed"}

EDGE_CASES = {
    "empty": "",
    "very short": "Hello there. Thanks!",
    "ambiguous mix": "Note: the API returned 3 errors. She said it was fine. # TODO check config",
}


def load_docs() -> Dict[str, str]:
    """Read every document in ``data/`` listed in :data:`DOCUMENTS`."""
    docs = {}
    for name in DOCUMENTS:
        with open(os.path.join(DATA_DIR, name), encoding="utf-8") as fh:
            docs[name] = fh.read()
    return docs


def load_qa() -> List[Dict[str, str]]:
    """Load the gold question/answer pairs used for retrieval readiness."""
    with open(os.path.join(DATA_DIR, "qa.json"), encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
def detection_table(docs: Dict[str, str]) -> List[Dict[str, Any]]:
    """Task 2: detector output for every document (type, confidence, class probabilities)."""
    rows = []
    for name, text in docs.items():
        d = detect_with_scores(text)
        rows.append({"document": name, "expected": DOCUMENTS[name][1], "detected": d["type"],
                     "correct": d["type"] == DOCUMENTS[name][1], "confidence": d["confidence"],
                     "margin": d["margin"], **{f"p_{k}": v for k, v in d["scores"].items()}})
    return rows


def edge_case_table(cfg: ChunkConfig) -> List[Dict[str, Any]]:
    """Low-confidence / degenerate inputs: what does the controller do?"""
    rows = []
    for name, text in EDGE_CASES.items():
        rep = chunk_document_with_report(text, cfg)
        rows.append({"case": name, "detected": rep["detection"]["type"], "confidence": rep["detection"]["confidence"],
                     "pipeline": rep["pipeline"] if text.strip() else "-", "fallback": rep["fallback_used"],
                     "n_chunks": len(rep["chunks"])})
    return rows


def controller_table(docs: Dict[str, str], cfg: ChunkConfig) -> Tuple[List[Dict[str, Any]], Dict[str, list]]:
    """Task 3/6: run the full adaptive controller on every document."""
    rows, outputs = [], {}
    for name, text in docs.items():
        rep = chunk_document_with_report(text, cfg, doc_id=name.rsplit(".", 1)[0])
        ch = rep["chunks"]
        outputs[name] = ch
        m = evaluate_chunks(ch, text, cfg.max_tokens)
        rows.append({"document": name, "detected": rep["detection"]["type"], "confidence": rep["detection"]["confidence"],
                     "pipeline": rep["pipeline"], "fallback": rep["fallback_used"], "n_chunks": len(ch),
                     "mean_words": m["size_consistency"]["mean_words"], "mean_tokens": m["size_consistency"]["mean_tokens"],
                     "std_tokens": m["size_consistency"]["std_tokens"], "max_tokens": m["size_consistency"]["max_tokens"],
                     "token_compliance_pct": m["token_compliance"]["compliance_pct"], "overall_score": m["overall_score"]})
    return rows, outputs


def strategy_matrix(docs: Dict[str, str], cfg: ChunkConfig, qa: List[Dict[str, str]], k: int = 1):
    """Tasks 4/5: every single + hybrid pipeline on every document, with evaluation + retrieval metrics.

    Returns ``(rows, outputs)``; each row is one (document, pipeline) pair.
    """
    rows, outputs = [], {}
    for name, text in docs.items():
        res, outs = compare_strategies(text, SINGLE + HYBRID, cfg)
        doc_qa = [q for q in qa if q["doc"] == name]
        for r in res:
            r["document"] = name
            r["kind"] = "hybrid" if "+" in r["pipeline"] else "single"
            ret = retrieval_hit_rate(outs[r["pipeline"]], doc_qa, k=k)
            r.update({"hit_rate": ret["hit_rate@k"], "mrr": ret["mrr"], "answer_integrity": ret["answer_integrity"]})
            rows.append(r)
        outputs[name] = outs
    return rows, outputs


def aggregate(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Average each pipeline over all documents (macro average)."""
    import statistics
    out = []
    for p in dict.fromkeys(r["pipeline"] for r in rows):
        sub = [r for r in rows if r["pipeline"] == p]
        avg = lambda key: round(statistics.fmean(float(r[key]) for r in sub if r[key] is not None), 4)
        out.append({"pipeline": p, "kind": sub[0]["kind"], "n_chunks": avg("n_chunks"), "mean_tokens": avg("mean_tokens"),
                    "fragment_ratio": avg("fragment_ratio"), "redundancy": avg("redundancy"),
                    "boundary_alignment": avg("boundary_alignment"), "coherence": avg("coherence"),
                    "hit_rate": avg("hit_rate"), "mrr": avg("mrr"), "answer_integrity": avg("answer_integrity"),
                    "overall_score": avg("overall_score")})
    return out


def paired_improvements(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Hybrid vs the single strategy it extends, per document (overall score delta)."""
    idx = {(r["document"], r["pipeline"]): r for r in rows}
    out = []
    for doc in dict.fromkeys(r["document"] for r in rows):
        for hyb, single in PAIRS.items():
            h, s = idx[(doc, hyb)], idx[(doc, single)]
            out.append({"document": doc, "hybrid": hyb, "single": single, "single_score": s["overall_score"],
                        "hybrid_score": h["overall_score"], "delta": round(h["overall_score"] - s["overall_score"], 4)})
    return out


def adaptive_vs_baselines(rows: List[Dict[str, Any]], ctrl: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Adaptive engine score vs the best / mean / worst single strategy for each document."""
    import statistics
    out = []
    for c in ctrl:
        singles = [r["overall_score"] for r in rows if r["document"] == c["document"] and r["kind"] == "single"]
        out.append({"document": c["document"], "adaptive": c["overall_score"], "best_single": max(singles),
                    "mean_single": round(statistics.fmean(singles), 4), "worst_single": min(singles)})
    return out


def annotated_samples(docs: Dict[str, str], outputs: Dict[str, Dict[str, list]], cfg: ChunkConfig) -> List[Dict[str, Any]]:
    """Pick real chunks and explain why they are good or bad (brief: >= 3 annotated chunks)."""
    items: List[Dict[str, Any]] = []
    # GOOD: a structure-aware chunk with a heading path
    for c in outputs["markdown_readme.md"]["structure+sentence+token"]:
        if c["metadata"].get("section_path", [""])[-1:] == ["Troubleshooting"]:
            items.append({"verdict": "GOOD", "doc": "markdown_readme.md", "pipeline": c["strategy"], "chunk": c,
                          "why": "Starts at a heading and ends at a sentence end. The whole troubleshooting procedure is self-contained, "
                                 "and the breadcrumb ['Troubleshooting'] in metadata lets a retriever filter or re-rank by section."})
            break
    # BAD: fixed-size chunk starting/ending mid-sentence
    for c in outputs["technical_rag_explainer.txt"]["fixed"]:
        t = c["chunk"].strip()
        if not t[:1].isupper() and not t.endswith("."):
            items.append({"verdict": "BAD", "doc": "technical_rag_explainer.txt", "pipeline": "fixed", "chunk": c,
                          "why": "Fixed-size cut: starts in the middle of a sentence and ends before the thought is finished. Its embedding "
                                 "mixes the tail of one idea with the head of another, so a question about either idea matches it weakly."})
            break
    # BAD: semantic fragment
    frag = [c for c in outputs["narrative_story.txt"]["semantic"] if c["tokens"] < 30]
    if frag:
        items.append({"verdict": "BAD", "doc": "narrative_story.txt", "pipeline": "semantic", "chunk": frag[0],
                      "why": f"Pure semantic chunking over-fragments: this chunk has only {frag[0]['tokens']} tokens. Locally on-topic, but it lacks "
                             "the surrounding context an LLM needs. The hybrid 'semantic + merge + token' stage fixes this by merging fragments."})
    # GOOD: sentence-aligned overlap
    ov = [c for c in outputs["plain_meeting_notes.txt"]["sentence_overlap+token"] if c["metadata"]["chunk_index"] == 1]
    if ov:
        items.append({"verdict": "GOOD", "doc": "plain_meeting_notes.txt", "pipeline": ov[0]["strategy"], "chunk": ov[0],
                      "why": "Begins with the last sentence of the previous chunk (sentence-aligned overlap) so context that straddles the "
                             "boundary is present in both neighbours, while every chunk still starts and ends on a sentence boundary."})
    # GOOD: merged semantic chunk
    mg = [c for c in outputs["narrative_story.txt"]["semantic+merge+token"] if c["metadata"].get("merged_from", 1) > 1]
    if mg:
        items.append({"verdict": "GOOD", "doc": "narrative_story.txt", "pipeline": mg[0]["strategy"], "chunk": mg[0],
                      "why": f"Several topic-coherent fragments (merged_from={mg[0]['metadata']['merged_from']}) were combined into one "
                             f"{mg[0]['tokens']}-token chunk: big enough to carry context, still below the token limit, ending on a sentence boundary."})
    return items
