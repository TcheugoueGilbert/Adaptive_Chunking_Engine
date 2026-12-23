# Building Reliable Search: A Field Report

When our team first shipped semantic search, everything looked fine in the demo. Then real users arrived with real questions, and we learned how much of retrieval quality is decided long before a query is ever typed. This report walks through what we found, what we changed and what we still do not know.

## The problem

Our knowledge base mixed three kinds of material: product documentation with clean headings, long customer stories, and short technical notes written by engineers in a hurry. We chunked all of it with one fixed rule, 500 characters per piece, because that was the quickest thing to build.

The results were uneven. Documentation chunks often began in the middle of a procedure. Stories were cut where the emotion peaked. Engineering notes survived, mostly because they were short already.

## What we measured

We sampled two hundred chunks and read each one. About a third started or ended mid-sentence, and a smaller group contained only a heading and nothing else. Those two groups accounted for most of the failed searches we later traced.

```python
def fixed_size_chunk(text, chunk_size):
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
```

The function above is the entire strategy we had been running in production. It is simple, fast and completely unaware of meaning.

## The fix

We stopped treating chunking as a single setting. Documentation is now split along its headings, then packed by sentences, then capped at 160 tokens. Stories are grouped by topic shifts. Engineering notes keep their sentences intact. Each chunk carries its heading path and source offsets, so a wrong answer can be traced back to its origin in seconds.

Honestly, the story chunks are still the weakest. When a narrator drifts from a memory to a feeling, no similarity score can say whether the break is natural. We accept that for now and review samples every week.

## Lessons

Read your chunks. Measure them. Let the type of document choose the method, and keep a safe default for the cases where you cannot tell.
