<h1 align="center">Adaptive Chunking Engine</h1>
<p align="center"><b>Detect the document type. Pick the right chunking strategy. Prove it with numbers.</b><br>
A modular, extensible chunking system for production RAG pipelines - pure Python, offline by default.</p>

<p align="center">
<img alt="python" src="https://img.shields.io/badge/python-3.10%2B-blue">
<img alt="tests" src="https://img.shields.io/badge/tests-55%20passing-brightgreen">
<img alt="deps" src="https://img.shields.io/badge/core%20deps-numpy-lightgrey">
<img alt="license" src="https://img.shields.io/badge/license-MIT-green">
</p>

---

## Why this exists

Most RAG systems chunk every document with one fixed rule (for example *"500 characters"*). That is easy to build and
quietly harmful: chunks start mid-word, cut answers in half, glue unrelated sections together, or fragment a story into
context-free crumbs. **Chunking is a design decision that depends on what the document is.**

This engine makes that decision automatically:

```
document ──► detector ──► controller ──► pipeline of stages ──► structured chunks ──► evaluation
            (type +        (type ->       structure + sentence     {chunk, strategy,     (5 metrics +
           confidence)     pipeline,      + semantic + merge        length, tokens,       retrieval
                           fallback)      + token limit)            metadata}             readiness)
```

## Highlights

| | |
|---|---|
| **5 core strategies** | `fixed_size_chunk`, `chunk_with_overlap`, `sentence_chunker`, `token_chunk`, `semantic_chunk` (+ `structure_chunk`, `paragraph_chunk`) |
| **Document detector** | 4 types (`markdown`, `technical_documentation`, `narrative`, `plain_text`), interpretable heuristics, calibrated confidence + margin |
| **Composable hybrids** | A pipeline is just a string: `"structure+sentence+token"`. Add stages or types without touching existing code |
| **Safe by construction** | Hard token ceiling on every pipeline, low-confidence fallback, full input validation |
| **Traceable output** | Every chunk carries `doc_id`, `chunk_id`, character offsets, section breadcrumb, detection confidence, strategy chain |
| **Evaluation built in** | size consistency, token compliance, redundancy, semantic coherence, context preservation + gold-set retrieval hit-rate |
| **Dashboard** | One command generates an HTML dashboard with charts and tables |
| **Deployable** | CLI, Python API, FastAPI service, Dockerfile |

## Quick start

```bash
git clone <your-repo-url> adaptive-chunking-engine && cd adaptive-chunking-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py                  # full demo + experiments (≈ 5 s) -> output_samples/ and results/
open results/dashboard.html     # charts, tables, edge cases
python -m pytest -q             # 55 tests
```

### Use it from Python

```python
from chunking_engine import chunk_document, chunk_document_with_report, chunk_with_pipeline, evaluate_chunks

text = open("data/markdown_readme.md").read()

chunks = chunk_document(text)                      # detect -> select -> chunk
print(chunks[2]["chunk"][:80])
print(chunks[2]["metadata"]["section_path"])       # ['Atlas Notes CLI', 'Installation', 'Docker']

report = chunk_document_with_report(text)          # + the decision trail
print(report["detection"]["type"], report["detection"]["confidence"], report["pipeline"])
# markdown 0.63 structure+sentence+token

forced = chunk_with_pipeline(text, "semantic+merge+token")   # any chain of stages
print(evaluate_chunks(forced, text)["overall_score"])
```

Each chunk has the same shape, whatever produced it:

```json
{
  "chunk": "## Troubleshooting\n\nIf search returns nothing ...",
  "strategy": "structure + sentence + token",
  "length": 51,
  "tokens": 60,
  "metadata": {
    "doc_id": "markdown_readme", "chunk_id": "markdown_readme-0007", "chunk_index": 7, "n_chunks": 9,
    "start_char": 1974, "end_char": 2281, "section_path": ["Atlas Notes CLI", "Troubleshooting"],
    "doc_type": "markdown", "detection_confidence": 0.6268, "fallback": false,
    "strategy_chain": ["structure", "sentence", "token"]
  }
}
```
`length` = words, `tokens` = tokens.

### Command line

```bash
python main.py --file notes.md                                   # adaptive, human-readable summary
python main.py --file notes.md --json > chunks.json              # machine-readable
python main.py --file notes.md --pipeline "sentence_overlap+token"   # force a pipeline
```

### HTTP service

```bash
uvicorn api:app --port 8000            # or: docker build -t adaptive-chunking . && docker run -p 8000:8000 adaptive-chunking
curl -s localhost:8000/chunk -H 'content-type: application/json' \
     -d '{"text": "# Title\n\nSome text. More text.", "evaluate": true}' | jq '.pipeline, .n_chunks'
```
Endpoints: `GET /health`, `GET /pipelines`, `POST /detect`, `POST /chunk`. Interactive docs at `/docs`.

## How it works

### 1. Detection (`detector.py`)
Interpretable features (Markdown/HTML header density, code fences, lists, technical-vocabulary ratio, identifier ratio,
pronoun and past-tense ratios, dialogue quotes, sentence/paragraph length, lower-case sentence starts) feed one scorer per
type. Scores go through a temperature softmax, giving **confidence** (winner probability) and **margin** (gap to runner-up).

### 2. Strategy selection (`controller.py`)

| Detected type | Pipeline | Why |
|---|---|---|
| `markdown` | `structure + sentence + token` | Headings are free semantic boundaries; sentence packing stays inside sections; the token cap is a safety net |
| `technical_documentation` | `sentence + token` | Procedures and definitions must stay whole; hard token limit for embedding models |
| `narrative` | `semantic + merge + token` | Topic shifts are the real boundaries; the merge stage removes context-free fragments |
| `plain_text` | `sentence_overlap + token` | No structure to exploit; sentence-aligned overlap protects facts that straddle a boundary |
| *low confidence / unknown* | `sentence + token` | Conservative fallback: never cuts a sentence, never exceeds the token limit |

### 3. Stages (composable)
`structure` · `paragraph` · `fixed` · `overlap` · `sentence` · `sentence_overlap` · `semantic` · `merge` · `token`.
Each stage is `(chunks, text, cfg) -> chunks`; a pipeline string chains them.

### 4. Evaluation (`evaluation.py`)

| Metric | Meaning |
|---|---|
| Size consistency | mean / variance / std / CV of chunk length, share of tiny fragments |
| Token compliance | % of chunks within the token limit |
| Redundancy | share of characters covered by more than one chunk |
| Semantic coherence | mean cosine similarity of consecutive sentences inside a chunk |
| Context preservation | % of chunk boundaries on sentence boundaries (+ heading integrity for structured docs) |
| Retrieval readiness | hit-rate@k, MRR and answer integrity on a gold question/answer set |

## Results (6 documents, 10 pipelines)

| Pipeline | Kind | Boundary alignment | Fragments | Redundancy | Mean score |
|---|---|---|---|---|---|
| structure + sentence + token | hybrid | 1.00 | 0.02 | 0.00 | **0.80** |
| semantic + merge + token | hybrid | 1.00 | 0.00 | 0.00 | 0.76 |
| sentence + token | hybrid | 1.00 | 0.03 | 0.00 | 0.76 |
| semantic (alone) | single | 1.00 | **0.74** | 0.00 | 0.74 |
| sentence_overlap + token | hybrid | 1.00 | 0.04 | 0.12 | 0.71 |
| structure (alone) | single | 0.67 | 0.02 | 0.00 | 0.58 |
| token (alone) | single | 0.31 | 0.04 | 0.00 | 0.55 |
| overlap (alone) | single | 0.14 | 0.00 | 0.14 | 0.49 |
| fixed (alone) | single | 0.13 | 0.12 | 0.00 | 0.49 |

* Layering helps most where the single strategy is blind: `sentence + token` vs `fixed` **+0.27**, `sentence_overlap + token`
  vs `overlap` **+0.22**, `structure + sentence + token` vs `sentence` **+0.05** (**+0.14** on the two structured documents).
* Pure semantic chunking produces fragments (74% of chunks < 30 tokens); the `merge` stage removes them.
* **Honest caveats** (details in the technical report): the adaptive choice is the best single option on 3 of 6 documents,
  beats it on 1, and loses on 2 (e.g. informal meeting notes, where the overlap redundancy penalty outweighs its benefit);
  the retrieval gold set is small (23 questions) and favours larger chunks at hit@1; the offline hashing embedding is a
  weak proxy for neural embeddings.

Regenerate every number with `python main.py`; raw results are in `results/results.json` and `results/strategy_matrix.csv`.

## Project layout

```
chunking_engine/
├── strategies.py     # core chunking strategy implementations (+ structure, paragraph, token enforcement)
├── detector.py       # document type detection: features, scorers, confidence
├── controller.py     # strategy selection and orchestration (pipelines, stages, fallback)
├── evaluation.py     # chunk quality evaluation framework + retrieval readiness
└── utils.py          # tokeniser, sentence splitter, offline embeddings
main.py               # entry point: demo, experiments, CLI
experiments.py        # experiment logic (comparison tables)
reporting.py          # figures + HTML dashboard
api.py                # optional FastAPI service
data/                 # 6 sample documents + qa.json (gold questions)
output_samples/       # chunk listings (.txt/.json) and annotated good/bad chunks
results/              # results.json, strategy_matrix.csv, dashboard.html, figures/
tests/                # 55 pytest tests
```

## Configuration

`ChunkConfig` (all optional): `max_tokens=160`, `max_words=100`, `min_tokens=60`, `semantic_threshold=0.05`,
`low_confidence=0.55`, `sentence_overlap=1`, `window_chars=700`, `window_overlap=120`, `fallback_pipeline="sentence+token"`.

Environment switches: `CHUNKING_USE_TIKTOKEN=1` (exact GPT tokens), `CHUNKING_USE_ST=1` (sentence-transformers embeddings).

## Extending

```python
from chunking_engine import register_scorer, register_stage, register_pipeline

register_scorer("legal_contract", lambda f, text: 1.0 if text.count("WHEREAS") > 2 else 0.0)   # 1. detect it
register_stage("clauses", my_clause_splitter)                                                     # 2. (optional) new stage
register_pipeline("legal_contract", "clauses+sentence+token")                                     # 3. map type -> pipeline
```
No existing function changes.

## Limitations & roadmap
* Detector is heuristic and was tuned on 6 documents - treat confidence as relative, validate on your corpus.
* Default tokeniser is a regex approximation (usually under-counts BPE tokens); enable tiktoken for exact limits.
* Sentence splitter is rule-based and English-centric.
* Roadmap: learned detector (logistic regression on the same features), cross-encoder coherence, parent/child chunk
  expansion, per-domain threshold calibration, streaming mode for very large files.

## License
MIT.
