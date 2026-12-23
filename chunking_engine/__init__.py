"""Adaptive Chunking Engine for RAG systems.

Public API
----------
>>> from chunking_engine import chunk_document
>>> chunks = chunk_document(text)
"""
from .controller import (ChunkConfig, chunk_document, chunk_document_with_report, chunk_with_pipeline,
                         register_pipeline, register_stage, PIPELINES)
from .detector import detect_document_type, detect_with_scores, register_scorer
from .evaluation import evaluate_chunks, compare_strategies

__all__ = [
    "ChunkConfig", "chunk_document", "chunk_document_with_report", "chunk_with_pipeline",
    "register_pipeline", "register_stage", "PIPELINES",
    "detect_document_type", "detect_with_scores", "register_scorer",
    "evaluate_chunks", "compare_strategies",
]
__version__ = "1.0.0"
