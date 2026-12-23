# Annotated chunk samples

Every chunk below was produced by the engine; the verdicts explain *why* it is good or bad for retrieval.

## 1. GOOD - `structure + sentence + token` on `markdown_readme.md`

*60 tokens, 51 words, chars 1974-2281*

```text
## Troubleshooting

If search returns nothing for a note you just wrote, check that the watcher is running with `atlas status`. A stopped watcher is the most common cause of missing results. Running `atlas reindex` rebuilds the whole index from scratch and normally takes a few seconds for a thousand notes.
```

**Why:** Starts at a heading and ends at a sentence end. The whole troubleshooting procedure is self-contained, and the breadcrumb ['Troubleshooting'] in metadata lets a retriever filter or re-rank by section.

## 2. BAD - `fixed` on `technical_rag_explainer.txt`

*132 tokens, 111 words, chars 700-1400*

```text
pports approximate nearest-neighbour search, which returns the vectors closest to a query in milliseconds even when there are millions of them.

The query phase runs online. The user question is embedded with the same model used at ingestion. The index returns the top-k chunks by cosine similarity. An optional re-ranker, usually a cross-encoder, scores each question and chunk pair jointly and reorders the candidates. The best chunks are inserted into the prompt, and the language model generates an answer grounded in that context.

Chunking determines what the index can ever return. If a chunk is too large, its embedding blends several topics and the similarity score becomes blurry. If it is
```

**Why:** Fixed-size cut: starts in the middle of a sentence and ends before the thought is finished. Its embedding mixes the tail of one idea with the head of another, so a question about either idea matches it weakly.

## 3. BAD - `semantic` on `narrative_story.txt`

*27 tokens, 23 words, chars 0-135*

```text
The Lighthouse Keeper's Letter

Marta had kept the lamp at Harrow Point for nineteen winters, and she had never once received a letter.
```

**Why:** Pure semantic chunking over-fragments: this chunk has only 27 tokens. Locally on-topic, but it lacks the surrounding context an LLM needs. The hybrid 'semantic + merge + token' stage fixes this by merging fragments.

## 4. GOOD - `sentence_overlap + token` on `plain_meeting_notes.txt`

*107 tokens, 98 words, chars 453-1010*

```text
we talked about the spring catalogue for a while. the print deadline is the twelfth and the photos are only half done. dana will chase the photographer on wednesday. luis said the new supplier sent samples and the colours look different from the website which might cause returns. i said we should order a few more samples before we decide anything. priya agreed but said budget is tight this month.

someone asked about the customer survey. it has been open for two weeks and only around ninety people replied. we think the email subject line was too long.
```

**Why:** Begins with the last sentence of the previous chunk (sentence-aligned overlap) so context that straddles the boundary is present in both neighbours, while every chunk still starts and ends on a sentence boundary.

## 5. GOOD - `semantic + merge + token` on `narrative_story.txt`

*79 tokens, 71 words, chars 0-377*

```text
The Lighthouse Keeper's Letter

Marta had kept the lamp at Harrow Point for nineteen winters, and she had never once received a letter. So when the supply boat left a thin cream envelope on the stone step, she carried it up the spiral stairs as if it might break. The wind pushed against the tower and the glass hummed softly, and she sat down beside the great lens to open it.
```

**Why:** Several topic-coherent fragments (merged_from=3) were combined into one 79-token chunk: big enough to carry context, still below the token limit, ending on a sentence boundary.
