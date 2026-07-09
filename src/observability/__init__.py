"""Observability layer — Langfuse tracing/cost/latency/scoring.

Everything here is opt-in and best-effort: when Langfuse is disabled or misconfigured,
all helpers no-op so the answer path is never affected.
"""
from src.observability.langfuse_client import (
    get_langfuse,
    is_enabled,
    observe_query,
    log_generation,
    gemini_cost,
    langgraph_callbacks,
    flush,
)

__all__ = [
    "get_langfuse",
    "is_enabled",
    "observe_query",
    "log_generation",
    "gemini_cost",
    "langgraph_callbacks",
    "flush",
]
