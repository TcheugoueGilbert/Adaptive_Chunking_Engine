#!/usr/bin/env python3
"""Entry point and end-to-end demonstration of the Adaptive Chunking Engine.

Usage
-----
    python main.py                       # full demo + experiments -> output_samples/ and results/
    python main.py --file notes.md       # chunk one file with the adaptive engine, print a summary
    python main.py --file notes.md --json    # ... and print the chunks as JSON
    python main.py --file notes.md --pipeline "semantic+merge+token"   # force a pipeline
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import experiments as E  # noqa: E402
from chunking_engine import ChunkConfig, chunk_with_pipeline  # noqa: E402
from chunking_engine.controller import chunk_document_with_report  # noqa: E402

OUT = os.path.join(ROOT, "output_samples")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")


def hr(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def print_table(rows, cols, widths=None):
    widths = widths or [max(len(str(c)), *(len(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])) for r in rows)) for c in cols]
    print("  ".join(str(c).ljust(w) for c, w in zip(cols, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join((f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])).ljust(w) for c, w in zip(cols, widths)))


def write_chunks_txt(path, title, report, text):
    """Human-readable chunk listing (one block per chunk, with metadata)."""
    d, ch = report["detection"], report["chunks"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{title}\nDetected type : {d['type']} (confidence {d['confidence']:.2f}, margin {d['margin']:.2f})\n"
                 f"Pipeline      : {report['pipeline']}  (fallback used: {report['fallback_used']})\nChunks        : {len(ch)}\n")
        for c in ch:
            m = c["metadata"]
            fh.write("\n" + "-" * 78 + f"\n[{m['chunk_id']}] strategy={c['strategy']} | words={c['length']} | tokens={c['tokens']} "
                     f"| chars={m['start_char']}-{m['end_char']}"
                     + (f" | section={' > '.join(m['section_path'])}" if m.get("section_path") else "") + "\n" + "-" * 78 + "\n")
            fh.write(c["chunk"].strip() + "\n")


def write_annotations(path, items):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# Annotated chunk samples\n\nEvery chunk below was produced by the engine; the verdicts explain *why* it is good or bad "
                 "for retrieval.\n")
        for i, it in enumerate(items, 1):
            c = it["chunk"]
            txt = c["chunk"].strip()
            if len(txt) > 700:
                txt = txt[:420].rstrip() + "\n[...]\n" + txt[-220:].lstrip()
            fh.write(f"\n## {i}. {it['verdict']} - `{it['pipeline']}` on `{it['doc']}`\n\n"
                     f"*{c['tokens']} tokens, {c['length']} words, chars {c['metadata']['start_char']}-{c['metadata']['end_char']}*\n\n"
                     f"```text\n{txt}\n```\n\n**Why:** {it['why']}\n")


def run_demo() -> None:
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    cfg = ChunkConfig()
    docs, qa = E.load_docs(), E.load_qa()

    hr("TASK 2 - Document type detection (6 documents, 4 types)")
    det = E.detection_table(docs)
    print_table(det, ["document", "expected", "detected", "confidence", "margin"])
    print(f"\ncorrect: {sum(r['correct'] for r in det)}/{len(det)}")

    hr("TASK 3 - Adaptive controller: detect -> select -> chunk")
    ctrl, outputs = E.controller_table(docs, cfg)
    print_table(ctrl, ["document", "detected", "pipeline", "n_chunks", "mean_tokens", "max_tokens", "token_compliance_pct", "overall_score"])
    edge = E.edge_case_table(cfg)
    print("\nLow-confidence / degenerate inputs:")
    print_table(edge, ["case", "detected", "confidence", "pipeline", "fallback", "n_chunks"])

    hr("TASKS 4-5 - Single vs hybrid strategies, evaluated on every document")
    rows, strat_out = E.strategy_matrix(docs, cfg, qa, k=1)
    agg = E.aggregate(rows)
    print_table(sorted(agg, key=lambda r: -r["overall_score"]),
                ["pipeline", "kind", "n_chunks", "mean_tokens", "fragment_ratio", "redundancy", "boundary_alignment", "hit_rate", "mrr", "overall_score"])
    pairs = E.paired_improvements(rows)
    print("\nHybrid vs the single strategy it extends (mean score gain over 6 documents):")
    for k in dict.fromkeys((p["hybrid"], p["single"]) for p in pairs):
        sub = [p["delta"] for p in pairs if (p["hybrid"], p["single"]) == k]
        print(f"  {k[0]:26s} vs {k[1]:9s} {sum(sub) / len(sub):+.3f}")
    base = E.adaptive_vs_baselines(rows, ctrl)

    hr("TASK 6 - Output samples, annotated chunks, figures, dashboard")
    names = {"markdown_readme.md": "markdown_chunks.txt", "technical_rag_explainer.txt": "technical_chunks.txt",
             "mixed_document.md": "mixed_chunks.txt", "narrative_story.txt": "narrative_chunks.txt",
             "blog_mixed_opinion.txt": "blog_chunks.txt", "plain_meeting_notes.txt": "plain_chunks.txt"}
    for doc, fn in names.items():
        rep = chunk_document_with_report(docs[doc], cfg, doc_id=doc.rsplit(".", 1)[0])
        write_chunks_txt(os.path.join(OUT, fn), f"Adaptive chunking of {doc}", rep, docs[doc])
        with open(os.path.join(OUT, fn.replace(".txt", ".json")), "w", encoding="utf-8") as fh:
            json.dump({"document": doc, "detection": rep["detection"], "pipeline": rep["pipeline"], "chunks": rep["chunks"]}, fh, indent=2)
    write_annotations(os.path.join(OUT, "annotated_chunks.md"), E.annotated_samples(docs, strat_out, cfg))
    for fn in os.listdir(OUT):
        print("  wrote output_samples/" + fn)

    with open(os.path.join(RES, "strategy_matrix.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(RES, "results.json"), "w", encoding="utf-8") as fh:
        json.dump({"detection": det, "controller": ctrl, "edge_cases": edge, "aggregate": agg, "paired_improvements": pairs,
                   "adaptive_vs_baselines": base, "config": cfg.__dict__}, fh, indent=2)

    import reporting as R
    figs = {"architecture": R.fig_architecture(os.path.join(FIG, "architecture.png")),
            "detection": R.fig_detection(det, os.path.join(FIG, "detection.png")),
            "tokens": R.fig_token_distribution(outputs, cfg.max_tokens, os.path.join(FIG, "token_distribution.png")),
            "scores": R.fig_pipeline_scores(agg, os.path.join(FIG, "pipeline_scores.png")),
            "heatmap": R.fig_metric_heatmap(sorted(agg, key=lambda r: -r["overall_score"]), os.path.join(FIG, "metric_heatmap.png")),
            "gain": R.fig_hybrid_gain(pairs, os.path.join(FIG, "hybrid_gain.png")),
            "adaptive": R.fig_adaptive_vs_baselines(base, os.path.join(FIG, "adaptive_vs_baselines.png"))}
    R.build_dashboard(os.path.join(RES, "dashboard.html"),
                      figs, {"controller": ctrl, "aggregate": sorted(agg, key=lambda r: -r["overall_score"]), "detection": det, "edge": edge})
    print("  wrote results/ (results.json, strategy_matrix.csv, dashboard.html, figures/)")
    print("\nDone. Open results/dashboard.html in a browser.")


def run_file(path: str, as_json: bool, pipeline: str | None) -> None:
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    cfg = ChunkConfig()
    if pipeline:
        chunks = chunk_with_pipeline(text, pipeline, cfg)
        info = {"pipeline": pipeline, "detection": None, "fallback_used": False}
    else:
        rep = chunk_document_with_report(text, cfg, doc_id=os.path.splitext(os.path.basename(path))[0])
        chunks, info = rep["chunks"], rep
    if as_json:
        print(json.dumps(chunks, indent=2, ensure_ascii=False))
        return
    d = info["detection"]
    print(f"{path}: " + (f"type={d['type']} (confidence {d['confidence']:.2f}), " if d else "") + f"pipeline={info['pipeline']}, {len(chunks)} chunks")
    for c in chunks:
        first = textwrap.shorten(c["chunk"], 90, placeholder="...")
        print(f"  #{c['metadata']['chunk_index']:02d} {c['tokens']:4d} tok  {first}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Adaptive chunking engine for RAG systems")
    ap.add_argument("--file", help="chunk a single text/markdown file instead of running the demo")
    ap.add_argument("--json", action="store_true", help="print chunks as JSON (with --file)")
    ap.add_argument("--pipeline", help='force a pipeline, e.g. "structure+sentence+token" (with --file)')
    a = ap.parse_args(argv)
    try:
        if a.file:
            run_file(a.file, a.json, a.pipeline)
        else:
            run_demo()
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
