"""Figures and the static HTML dashboard (matplotlib, no web server needed)."""
from __future__ import annotations

import base64
import html
import os
import statistics
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

PAL = {"single": "#8d99ae", "hybrid": "#2a9d8f", "accent": "#e76f51", "dark": "#264653", "gold": "#e9c46a"}
SHORT = {"markdown_readme.md": "Markdown README", "mixed_document.md": "Mixed report",
         "technical_rag_explainer.txt": "Technical explainer", "blog_mixed_opinion.txt": "Blog article",
         "narrative_story.txt": "Short story", "plain_meeting_notes.txt": "Meeting notes"}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def fig_architecture(path: str) -> str:
    """System architecture diagram (input -> detector -> controller -> stages -> chunks -> evaluation)."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=color, ec=PAL["dark"], lw=1.2))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="white" if color == PAL["dark"] else PAL["dark"])
        ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=7.6, color="white" if color == PAL["dark"] else "#333")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=PAL["dark"], lw=1.3))

    box(0.1, 1.7, 1.6, 1.2, "Document", "raw text\n(md, txt, html)", "#f1faee")
    box(2.1, 1.7, 2.0, 1.2, "detector.py", "features -> scorers\n-> type + confidence", PAL["gold"])
    box(4.5, 1.7, 2.1, 1.2, "controller.py", "type -> pipeline\nlow confidence -> fallback", PAL["dark"])
    box(7.0, 3.05, 2.0, 1.1, "strategies.py", "fixed, overlap, sentence,\ntoken, semantic, structure", "#a8dadc")
    box(7.0, 1.7, 2.0, 1.1, "stages", "structure + sentence\n+ merge + token", "#a8dadc")
    box(9.35, 1.7, 1.5, 1.2, "Chunks", "text, strategy,\nlength, tokens,\nmetadata", "#f1faee")
    box(7.0, 0.2, 3.85, 1.1, "evaluation.py", "size - token compliance - redundancy\ncoherence - context preservation - retrieval", PAL["accent"])
    arrow(1.7, 2.3, 2.1, 2.3); arrow(4.1, 2.3, 4.5, 2.3); arrow(6.6, 2.5, 7.0, 2.3)
    arrow(6.6, 2.9, 7.0, 3.5); arrow(8.0, 3.05, 8.0, 2.8); arrow(9.0, 2.3, 9.35, 2.3); arrow(10.1, 1.7, 10.1, 1.3)
    ax.text(5.5, 4.35, "Adaptive Chunking Engine - architecture", ha="center", fontsize=12, fontweight="bold", color=PAL["dark"])
    return _save(fig, path)


def fig_detection(rows: List[Dict[str, Any]], path: str) -> str:
    """Stacked horizontal bars of class probabilities per document."""
    classes = ["markdown", "technical_documentation", "narrative", "plain_text"]
    cols = ["#2a9d8f", "#264653", "#e76f51", "#e9c46a"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = [SHORT[r["document"]] for r in rows][::-1]
    left = np.zeros(len(rows))
    for c, col in zip(classes, cols):
        vals = np.array([r[f"p_{c}"] for r in rows][::-1])
        ax.barh(labels, vals, left=left, color=col, label=c.replace("_", " "))
        left += vals
    ax.set_xlim(0, 1); ax.set_xlabel("probability"); ax.set_title("Detector output: class probabilities per document", fontweight="bold")
    ax.legend(ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    return _save(fig, path)


def fig_token_distribution(outputs: Dict[str, list], limit: int, path: str) -> str:
    """Token-count distribution of the adaptive engine's chunks, per document."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    names = list(outputs)
    data = [[c["tokens"] for c in outputs[n]] for n in names]
    bp = ax.boxplot(data, vert=False, patch_artist=True, tick_labels=[SHORT[n] for n in names], medianprops=dict(color="black"))
    for b in bp["boxes"]:
        b.set(facecolor=PAL["hybrid"], alpha=0.75)
    for i, d in enumerate(data, 1):
        ax.scatter(d, np.full(len(d), i), color=PAL["dark"], s=14, zorder=3)
    ax.axvline(limit, color=PAL["accent"], ls="--", lw=1.4); ax.text(limit + 2, 0.55, f"limit = {limit}", color=PAL["accent"], fontsize=8)
    ax.set_xlabel("tokens per chunk"); ax.set_title("Chunk size distribution (adaptive engine)", fontweight="bold"); ax.invert_yaxis()
    return _save(fig, path)


def fig_pipeline_scores(agg: List[Dict[str, Any]], path: str) -> str:
    """Macro-averaged overall score for every pipeline (single vs hybrid)."""
    agg = sorted(agg, key=lambda r: r["overall_score"])
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.barh([r["pipeline"] for r in agg], [r["overall_score"] for r in agg], color=[PAL[r["kind"]] for r in agg])
    for i, r in enumerate(agg):
        ax.text(r["overall_score"] + 0.005, i, f"{r['overall_score']:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, 1); ax.set_xlabel("overall quality score (mean over 6 documents)")
    ax.set_title("Single strategies (grey) vs hybrid pipelines (teal)", fontweight="bold")
    return _save(fig, path)


def fig_metric_heatmap(agg: List[Dict[str, Any]], path: str) -> str:
    """Heatmap pipeline x metric, columns min-max scaled so colours are comparable."""
    metrics = [("boundary_alignment", "boundary\nalignment", 1), ("coherence", "semantic\ncoherence", 1), ("fragment_ratio", "fragment\nratio", -1),
               ("redundancy", "redundancy", -1), ("answer_integrity", "answer\nintegrity", 1), ("hit_rate", "hit@1", 1), ("mrr", "MRR", 1)]
    names = [r["pipeline"] for r in agg]
    M = np.array([[r[m] for m, _, _ in metrics] for r in agg], dtype=float)
    S = np.zeros_like(M)
    for j, (_, _, sign) in enumerate(metrics):
        col = M[:, j]
        rng = col.max() - col.min()
        S[:, j] = 0.5 if rng == 0 else (col - col.min()) / rng
        if sign < 0:
            S[:, j] = 1 - S[:, j]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.imshow(S, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(metrics)), [m[1] for m in metrics], fontsize=8); ax.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if S[i, j] > 0.6 else "#222")
    ax.set_title("Metric heatmap (darker = better, column-normalised; numbers are raw values)", fontweight="bold", fontsize=10)
    return _save(fig, path)


def fig_hybrid_gain(pairs: List[Dict[str, Any]], path: str) -> str:
    """Mean overall-score gain of each hybrid over the single strategy it extends."""
    keys = list(dict.fromkeys((p["hybrid"], p["single"]) for p in pairs))
    means = [statistics.fmean(p["delta"] for p in pairs if (p["hybrid"], p["single"]) == k) for k in keys]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.bar([f"{h}\nvs {s}" for h, s in keys], means, color=[PAL["hybrid"] if m >= 0 else PAL["accent"] for m in means])
    for i, m in enumerate(means):
        ax.text(i, m + (0.008 if m >= 0 else -0.025), f"{m:+.2f}", ha="center", fontsize=9)
    ax.axhline(0, color="black", lw=0.8); ax.set_ylabel("mean score gain")
    ax.set_title("Does layering help? hybrid minus the single strategy it extends", fontweight="bold", fontsize=10)
    plt.setp(ax.get_xticklabels(), fontsize=7.5)
    return _save(fig, path)


def fig_adaptive_vs_baselines(rows: List[Dict[str, Any]], path: str) -> str:
    """Adaptive engine vs best / mean / worst fixed single strategy per document."""
    x = np.arange(len(rows)); w = 0.2
    fig, ax = plt.subplots(figsize=(9.5, 4))
    for k, (key, lab, col) in enumerate([("worst_single", "worst single", "#c9ada7"), ("mean_single", "mean single", PAL["single"]),
                                          ("best_single", "best single", PAL["dark"]), ("adaptive", "adaptive engine", PAL["hybrid"])]):
        ax.bar(x + (k - 1.5) * w, [r[key] for r in rows], w, label=lab, color=col)
    ax.set_xticks(x, [SHORT[r["document"]] for r in rows], fontsize=8, rotation=12); ax.set_ylim(0, 1); ax.set_ylabel("overall score")
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Adaptive engine vs single strategies (per document)", fontweight="bold")
    return _save(fig, path)


# --------------------------------------------------------------------------- #
def _table(rows: List[Dict[str, Any]], cols: List[str], heads: List[str] = None, fmt: Dict[str, str] = None) -> str:
    heads = heads or cols
    fmt = fmt or {}
    th = "".join(f"<th>{html.escape(h)}</th>" for h in heads)
    body = ""
    for r in rows:
        tds = ""
        for c in cols:
            v = r[c]
            tds += f"<td>{html.escape(fmt[c].format(v) if c in fmt and v is not None else str(v))}</td>"
        body += f"<tr>{tds}</tr>"
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _img(path: str, alt: str) -> str:
    with open(path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode()
    return f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}"><figcaption>{html.escape(alt)}</figcaption></figure>'


def build_dashboard(path: str, figs: Dict[str, str], tables: Dict[str, Any]) -> str:
    """Write a self-contained HTML dashboard (images embedded as base64)."""
    ctrl, agg, det = tables["controller"], tables["aggregate"], tables["detection"]
    correct = sum(r["correct"] for r in det)
    best = max(agg, key=lambda r: r["overall_score"])
    css = """
:root{--bg:#fff;--fg:#1d2b36;--muted:#5b6b77;--card:#f6f8fa;--line:#dde3e8;--accent:#2a9d8f}
@media(prefers-color-scheme:dark){:root{--bg:#10171d;--fg:#e6edf2;--muted:#9fb0bd;--card:#18222b;--line:#2b3947}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1060px;margin:0 auto;padding:24px 18px 60px}h1{margin:0 0 4px}h2{margin-top:36px;border-bottom:2px solid var(--accent);padding-bottom:4px}
.sub{color:var(--muted)}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}.kpi b{display:block;font-size:26px;color:var(--accent)}
table{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow-x:auto}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;white-space:nowrap}th{background:var(--card)}
figure{margin:14px 0;text-align:center}img{max-width:100%;border-radius:8px;border:1px solid var(--line);background:#fff}figcaption{color:var(--muted);font-size:12px}
"""
    kp = [("6", "documents processed"), (f"{correct}/{len(det)}", "document types detected correctly"),
          (f"{min(r['token_compliance_pct'] for r in ctrl):.0f}%", "worst-case token compliance (adaptive)"),
          (f"{best['overall_score']:.2f}", f"best mean score: {best['pipeline']}")]
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Adaptive Chunking Engine - Dashboard</title><style>{css}</style></head><body><main>
<h1>Adaptive Chunking Engine</h1><div class="sub">Evaluation dashboard - generated by <code>python main.py</code></div>
<div class="kpis">{''.join(f'<div class="kpi"><b>{a}</b>{b}</div>' for a, b in kp)}</div>
<h2>1. Architecture</h2>{_img(figs['architecture'], 'Component architecture')}
<h2>2. Document-type detection</h2>{_img(figs['detection'], 'Class probabilities per document')}
{_table(det, ['document', 'expected', 'detected', 'confidence', 'margin'], fmt={'confidence': '{:.2f}', 'margin': '{:.2f}'})}
<h2>3. Adaptive controller on each document</h2>
{_table(ctrl, ['document', 'detected', 'pipeline', 'n_chunks', 'mean_words', 'mean_tokens', 'max_tokens', 'token_compliance_pct', 'overall_score'], fmt={'overall_score': '{:.3f}'})}
{_img(figs['tokens'], 'Token distribution per chunk')}
<h2>4. Single strategies vs hybrid pipelines</h2>{_img(figs['scores'], 'Mean overall score per pipeline')}
{_table(agg, ['pipeline', 'kind', 'n_chunks', 'mean_tokens', 'fragment_ratio', 'redundancy', 'boundary_alignment', 'coherence', 'hit_rate', 'mrr', 'overall_score'], fmt={k: '{:.2f}' for k in ['n_chunks', 'mean_tokens', 'fragment_ratio', 'redundancy', 'boundary_alignment', 'coherence', 'hit_rate', 'mrr', 'overall_score']})}
{_img(figs['heatmap'], 'Metric heatmap')}{_img(figs['gain'], 'Hybrid gain over single strategies')}
<h2>5. Adaptive engine vs baselines</h2>{_img(figs['adaptive'], 'Adaptive vs single strategies')}
<h2>6. Edge cases</h2>{_table(tables['edge'], ['case', 'detected', 'confidence', 'pipeline', 'fallback', 'n_chunks'], fmt={'confidence': '{:.2f}'})}
</main></body></html>"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return path
