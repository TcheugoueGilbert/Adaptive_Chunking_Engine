"""Optional HTTP service wrapping the engine (FastAPI).

Run:  uvicorn api:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chunking_engine import (ChunkConfig, PIPELINES, __version__, chunk_document_with_report, chunk_with_pipeline,
                             detect_with_scores, evaluate_chunks)

app = FastAPI(title="Adaptive Chunking Engine", version=__version__)


class ChunkRequest(BaseModel):
    text: str = Field(..., description="Document text to chunk")
    doc_id: str = "doc"
    pipeline: Optional[str] = Field(None, description='Force a pipeline, e.g. "semantic+merge+token". Omit for adaptive mode.')
    max_tokens: int = Field(160, ge=10, le=8192)
    evaluate: bool = False


class DetectRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    """Liveness probe."""
    return {"status": "ok", "version": __version__}


@app.get("/pipelines")
def pipelines():
    """Document type -> pipeline mapping currently in use."""
    return PIPELINES


@app.post("/detect")
def detect(req: DetectRequest):
    """Classify a document and return per-class probabilities."""
    d = detect_with_scores(req.text)
    return {k: d[k] for k in ("type", "confidence", "margin", "scores")}


@app.post("/chunk")
def chunk(req: ChunkRequest):
    """Chunk a document adaptively (or with a forced pipeline) and optionally evaluate the result."""
    cfg = ChunkConfig(max_tokens=req.max_tokens)
    try:
        if req.pipeline:
            chunks = chunk_with_pipeline(req.text, req.pipeline, cfg)
            body = {"pipeline": req.pipeline, "detection": None, "fallback_used": False, "chunks": chunks}
        else:
            rep = chunk_document_with_report(req.text, cfg, req.doc_id)
            body = {k: rep[k] for k in ("pipeline", "detection", "fallback_used", "chunks")}
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    body["n_chunks"] = len(body["chunks"])
    if req.evaluate:
        body["evaluation"] = evaluate_chunks(body["chunks"], req.text, req.max_tokens)
    return body
