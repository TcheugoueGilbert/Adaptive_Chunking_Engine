"""Unit + integration tests: ``pytest -q`` from the project root."""
import json
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunking_engine import (ChunkConfig, chunk_document, chunk_document_with_report, chunk_with_pipeline,  # noqa: E402
                             detect_document_type, detect_with_scores, evaluate_chunks, register_pipeline,
                             register_scorer, register_stage, PIPELINES)
from chunking_engine import strategies as S  # noqa: E402
from chunking_engine.detector import SCORERS  # noqa: E402
from chunking_engine.evaluation import retrieval_hit_rate  # noqa: E402
from chunking_engine.utils import count_tokens, embed_sentences, split_sentences  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
KEYS = {"chunk", "strategy", "length", "tokens", "metadata"}


def read(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return fh.read()


# ---------------------------------------------------------------- Task 1 ----
class TestStrategies:
    def test_fixed_size_covers_text_exactly(self):
        t = "abcdefghij" * 25
        ch = S.fixed_size_chunk(t, 40)
        assert "".join(c["chunk"] for c in ch) == t
        assert all(len(c["chunk"]) <= 40 for c in ch)

    def test_output_format_is_consistent(self):
        t = "One two three. Four five six. Seven eight nine."
        sents = split_sentences(t)
        outs = [S.fixed_size_chunk(t, 20), S.chunk_with_overlap(t, 20, 5), S.sentence_chunker(sents, 4),
                S.token_chunk(t, 5, 1), S.semantic_chunk(sents, None, 0.0), S.structure_chunk(t)]
        for ch in outs:
            assert ch
            for c in ch:
                assert KEYS <= set(c)
                assert c["length"] == len(c["chunk"].split()) and c["tokens"] == count_tokens(c["chunk"])
                assert {"start_char", "end_char", "chunk_index"} <= set(c["metadata"])

    @pytest.mark.parametrize("fn,args", [(S.fixed_size_chunk, (5,)), (S.chunk_with_overlap, (5, 1)), (S.token_chunk, (5,))])
    def test_empty_and_whitespace_text(self, fn, args):
        assert fn("", *args) == [] and fn("   \n ", *args) == []

    def test_chunk_size_larger_than_document(self):
        for ch in (S.fixed_size_chunk("short text", 1000), S.chunk_with_overlap("short text", 1000, 10), S.token_chunk("short text", 1000)):
            assert len(ch) == 1 and ch[0]["chunk"] == "short text"

    def test_overlap_windows_share_text(self):
        t = " ".join(f"w{i}" for i in range(200))
        ch = S.chunk_with_overlap(t, 100, 30)
        for a, b in zip(ch, ch[1:]):
            assert b["metadata"]["start_char"] < a["metadata"]["end_char"]
        assert ch[-1]["metadata"]["end_char"] == len(t)

    def test_overlap_never_cuts_words(self):
        t = " ".join(["alphabet"] * 100)
        for c in S.chunk_with_overlap(t, 50, 10):
            assert set(c["chunk"].split()) == {"alphabet"}

    def test_token_chunk_hard_limit_and_offsets(self):
        t = read("technical_rag_explainer.txt")
        ch = S.token_chunk(t, 50, 10)
        assert all(c["tokens"] <= 50 for c in ch)
        for c in ch:  # offsets must slice back to the same text
            assert t[c["metadata"]["start_char"]:c["metadata"]["end_char"]] == c["chunk"]

    def test_sentence_chunker_never_splits_sentences(self):
        sents = split_sentences(read("narrative_story.txt"))
        ch = S.sentence_chunker(sents, 40)
        joined = " ".join(c["chunk"] for c in ch)
        assert joined.split() == " ".join(sents).split()
        assert all(c["length"] <= 40 or c["metadata"]["oversized"] for c in ch)

    def test_sentence_chunker_oversized_flag(self):
        ch = S.sentence_chunker(["word " * 50, "short one."], 10)
        assert ch[0]["metadata"]["oversized"] is True

    def test_semantic_chunk_splits_on_topic_change(self):
        sents = ["The cat sat on the mat.", "The cat chased the mouse.", "Quarterly revenue grew by ten percent.",
                 "Revenue growth beat analyst forecasts."]
        ch = S.semantic_chunk(sents, embed_sentences(sents), 0.05)
        assert len(ch) == 2 and "cat" in ch[0]["chunk"] and "Revenue" in ch[1]["chunk"]

    def test_semantic_threshold_monotonic(self):
        sents = split_sentences(read("blog_mixed_opinion.txt"))
        E = embed_sentences(sents)
        n = [len(S.semantic_chunk(sents, E, t)) for t in (-1.0, 0.0, 0.1, 0.3)]
        assert n == sorted(n) and n[0] == 1

    @pytest.mark.parametrize("call", [
        lambda: S.fixed_size_chunk(None, 5), lambda: S.fixed_size_chunk("x", 0), lambda: S.fixed_size_chunk("x", "5"),
        lambda: S.chunk_with_overlap("x", 5, 5), lambda: S.chunk_with_overlap("x", 5, -1), lambda: S.token_chunk("x", 3, 3),
        lambda: S.sentence_chunker("not a list", 5), lambda: S.sentence_chunker(["a"], 0),
        lambda: S.semantic_chunk(["a", "b"], np.zeros((1, 4)), 0.1), lambda: S.semantic_chunk(["a"], None, 2.0)])
    def test_input_validation(self, call):
        with pytest.raises((TypeError, ValueError)):
            call()

    def test_structure_chunk_sections_and_code_fence(self):
        md = "# A\ntext a\n\n## B\ntext b\n\n```python\n# not a heading\nx = 1\n```\n\n# C\ntext c\n"
        ch = S.structure_chunk(md)
        assert [c["metadata"]["section_path"] for c in ch] == [["A"], ["A", "B"], ["C"]]
        assert "# not a heading" in ch[1]["chunk"]

    def test_structure_chunk_without_headings_falls_back(self):
        assert S.structure_chunk("para one.\n\npara two.")[0]["strategy"] == "paragraph"

    def test_enforce_token_limit_splits_only_oversized(self):
        big = S.make_chunk("word " * 300, "x", 0, 1500, chunk_index=0)
        small = S.make_chunk("tiny chunk", "x", 1500, 1510, chunk_index=1)
        out = S.enforce_token_limit([big, small], 100)
        assert all(c["tokens"] <= 100 for c in out) and out[-1]["chunk"] == "tiny chunk"
        assert any(c["metadata"].get("token_split") for c in out)


# ---------------------------------------------------------------- Task 2 ----
class TestDetector:
    @pytest.mark.parametrize("name,expected", [("markdown_readme.md", "markdown"), ("mixed_document.md", "markdown"),
                                               ("technical_rag_explainer.txt", "technical_documentation"),
                                               ("blog_mixed_opinion.txt", "narrative"), ("narrative_story.txt", "narrative"),
                                               ("plain_meeting_notes.txt", "plain_text")])
    def test_sample_documents(self, name, expected):
        assert detect_document_type(read(name)) == expected

    def test_scores_are_probabilities(self):
        d = detect_with_scores(read("markdown_readme.md"))
        assert abs(sum(d["scores"].values()) - 1) < 1e-3 and 0 < d["confidence"] <= 1 and d["confidence"] == max(d["scores"].values())

    def test_html_headings_count_as_structure(self):
        assert detect_document_type("<h1>Title</h1>\n<p>x</p>\n<h2>Part</h2>\n<p>y</p>\n<h2>More</h2>\n<h3>Deep</h3>") == "markdown"

    def test_empty_and_invalid(self):
        assert detect_with_scores("  ")["confidence"] == 0.0
        with pytest.raises(TypeError):
            detect_document_type(123)

    def test_register_scorer_extends_detector(self):
        register_scorer("shouting", lambda f, t: 1.0 if t.isupper() else 0.0)
        try:
            assert detect_document_type("THIS IS ALL CAPS TEXT. SO LOUD.") == "shouting"
        finally:
            SCORERS.pop("shouting")


# ---------------------------------------------------------------- Task 3 ----
class TestController:
    def test_chunk_document_returns_list_of_chunks(self):
        ch = chunk_document(read("markdown_readme.md"))
        assert isinstance(ch, list) and ch and all(KEYS <= set(c) for c in ch)
        m = ch[0]["metadata"]
        assert m["doc_type"] == "markdown" and m["chunk_id"].endswith("0000") and "detection_confidence" in m

    def test_strategy_mapping(self):
        assert chunk_document_with_report(read("markdown_readme.md"))["pipeline"] == PIPELINES["markdown"]
        assert chunk_document_with_report(read("technical_rag_explainer.txt"))["pipeline"] == PIPELINES["technical_documentation"]

    def test_low_confidence_uses_fallback(self):
        rep = chunk_document_with_report("Note: the API returned 3 errors. She said it was fine. # TODO check config")
        assert rep["fallback_used"] and rep["pipeline"] == ChunkConfig().fallback_pipeline

    def test_empty_text(self):
        assert chunk_document("") == [] and chunk_document("  \n") == []

    def test_invalid_text_type(self):
        with pytest.raises(TypeError):
            chunk_document(None)

    def test_token_limit_always_respected_even_without_punctuation(self):
        text = " ".join(f"word{i}" for i in range(3000))  # one giant "sentence"
        cfg = ChunkConfig(max_tokens=100)
        for p in ("sentence+token", "sentence_overlap+token", "structure+sentence+token", "overlap+token"):
            ch = chunk_with_pipeline(text, p, cfg)
            assert len(ch) > 20 and all(c["tokens"] <= 100 for c in ch), p

    def test_chunks_trace_back_to_source(self):
        text = read("narrative_story.txt")
        for p in ("sentence+token", "semantic+merge+token", "sentence_overlap+token"):
            for c in chunk_with_pipeline(text, p):
                assert text[c["metadata"]["start_char"]:c["metadata"]["end_char"]] == c["chunk"]

    def test_hybrid_labels_and_chain(self):
        c = chunk_with_pipeline(read("markdown_readme.md"), "structure+sentence+token")[0]
        assert c["strategy"] == "structure + sentence + token" and c["metadata"]["strategy_chain"] == ["structure", "sentence", "token"]

    def test_section_path_survives_pipeline(self):
        ch = chunk_with_pipeline(read("markdown_readme.md"), "structure+sentence+token")
        assert any(c["metadata"].get("section_path") == ["Atlas Notes CLI", "Configuration", "Index options"] for c in ch)

    def test_coverage_no_text_lost(self):
        text = read("technical_rag_explainer.txt")
        ch = chunk_with_pipeline(text, "sentence+token")
        assert re.sub(r"\s+", "", "".join(c["chunk"] for c in ch)) == re.sub(r"\s+", "", text)

    def test_extensibility_new_type_without_touching_existing_code(self):
        register_stage("shout", lambda chunks, text, cfg: [dict(c, chunk=c["chunk"].upper()) for c in chunks])
        register_scorer("csv_like", lambda f, t: 1.0 if t.count(",") > 5 and "\n" in t else 0.0)
        register_pipeline("csv_like", "paragraph+shout+token")
        try:
            rep = chunk_document_with_report("a,b,c,d\n1,2,3,4\n5,6,7,8\n")
            assert rep["detection"]["type"] == "csv_like" and rep["pipeline"] == "paragraph+shout+token"
        finally:
            SCORERS.pop("csv_like"); PIPELINES.pop("csv_like")

    def test_unknown_stage_rejected(self):
        with pytest.raises(ValueError):
            chunk_with_pipeline("text", "sentence+nonsense")


# ---------------------------------------------------------------- Task 5 ----
class TestEvaluation:
    def test_metric_keys(self):
        t = read("markdown_readme.md")
        m = evaluate_chunks(chunk_with_pipeline(t, "structure+sentence+token"), t, 160)
        assert {"size_consistency", "token_compliance", "redundancy", "semantic_coherence", "context_preservation", "overall_score"} <= set(m)
        assert 0 <= m["overall_score"] <= 1 and m["token_compliance"]["compliance_pct"] == 100.0

    def test_overlap_has_redundancy_fixed_has_none(self):
        t = read("technical_rag_explainer.txt")
        assert evaluate_chunks(chunk_with_pipeline(t, "fixed"), t)["redundancy"]["redundancy_ratio"] == 0
        assert evaluate_chunks(chunk_with_pipeline(t, "overlap"), t)["redundancy"]["redundancy_ratio"] > 0.05

    def test_sentence_aware_beats_fixed_on_boundaries(self):
        t = read("narrative_story.txt")
        a = evaluate_chunks(chunk_with_pipeline(t, "sentence+token"), t)
        b = evaluate_chunks(chunk_with_pipeline(t, "fixed"), t)
        assert a["context_preservation"]["boundary_alignment"] > b["context_preservation"]["boundary_alignment"]
        assert a["overall_score"] > b["overall_score"]

    def test_token_compliance_detects_violations(self):
        t = read("markdown_readme.md")
        m = evaluate_chunks(chunk_with_pipeline(t, "structure"), t, token_limit=60)
        assert m["token_compliance"]["compliance_pct"] < 100

    def test_invalid_input(self):
        assert evaluate_chunks([])["n_chunks"] == 0
        with pytest.raises(ValueError):
            evaluate_chunks([{"nope": 1}])

    def test_gold_answers_exist_and_retrieval_runs(self):
        qa = json.load(open(os.path.join(DATA, "qa.json"), encoding="utf-8"))
        norm = lambda s: " ".join(s.lower().split())
        for q in qa:
            assert norm(q["answer"]) in norm(read(q["doc"]))
        doc = "markdown_readme.md"
        r = retrieval_hit_rate(chunk_with_pipeline(read(doc), "structure+sentence+token"), [q for q in qa if q["doc"] == doc], k=3)
        assert r["answer_integrity"] == 1.0 and r["hit_rate@k"] >= 0.75


def test_main_runs_end_to_end(tmp_path):
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = subprocess.run([sys.executable, "main.py", "--file", "data/markdown_readme.md"], cwd=root, capture_output=True, text=True)
    assert p.returncode == 0 and "structure+sentence+token" in p.stdout
    p = subprocess.run([sys.executable, "main.py", "--file", "missing.txt"], cwd=root, capture_output=True, text=True)
    assert p.returncode == 1
