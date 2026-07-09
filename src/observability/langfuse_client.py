"""Thin, isolated wrapper around the Langfuse v3 (OTEL-based) SDK.

Design goals (mirror the repo's "any failure falls back" pattern, e.g. LLM_ANSWER_PROVIDER):
  * Opt-in: no-ops entirely when LANGFUSE_ENABLED is false or keys are missing.
  * Never break the caller: every public helper swallows its own exceptions.
  * Async/off-path: only reads token counts the model already returned + builds an
    in-memory object; the SDK flushes traces on a background thread.

The rest of the codebase imports ONLY from here, so the Langfuse dependency stays
confined to this module (swap Cloud <-> self-host by changing LANGFUSE_HOST only).
"""
import logging
import threading
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from config.settings import settings

logger = logging.getLogger(__name__)

# Singleton client (one per process), built lazily. `False` = tried and unavailable.
_CLIENT_LOCK = threading.Lock()
_CLIENT: Any = None
_INIT_DONE = False

# Cap any single input/output field before it leaves the process (privacy + payload size).
# Retrieved document content can be large and — on Cloud — egresses to Langfuse's servers.
_MASK_MAX_CHARS = 2000


def is_enabled() -> bool:
    return bool(
        settings.LANGFUSE_ENABLED
        and settings.LANGFUSE_PUBLIC_KEY
        and settings.LANGFUSE_SECRET_KEY
    )


def _mask(data: Any) -> Any:
    """Truncate long string fields before they're sent to Langfuse. Applied by the SDK to
    every traced input/output, so full retrieved-doc text never egresses in one piece."""
    try:
        if isinstance(data, str) and len(data) > _MASK_MAX_CHARS:
            return data[:_MASK_MAX_CHARS] + f"…[+{len(data) - _MASK_MAX_CHARS} chars masked]"
        if isinstance(data, dict):
            return {k: _mask(v) for k, v in data.items()}
        if isinstance(data, list):
            return [_mask(v) for v in data]
    except Exception:
        return data
    return data


def get_langfuse() -> Any:
    """Return a configured Langfuse client, or None when disabled/misconfigured/unavailable."""
    global _CLIENT, _INIT_DONE
    if not is_enabled():
        return None
    if _INIT_DONE:
        return _CLIENT
    with _CLIENT_LOCK:
        if _INIT_DONE:
            return _CLIENT
        try:
            from langfuse import Langfuse

            _CLIENT = Langfuse(
                public_key=settings.LANGFUSE_PUBLIC_KEY,
                secret_key=settings.LANGFUSE_SECRET_KEY,
                host=settings.LANGFUSE_HOST,
                mask=_mask,
            )
            logger.info("Langfuse observability enabled (host=%s)", settings.LANGFUSE_HOST)
        except Exception as exc:
            logger.info("Langfuse unavailable, tracing disabled: %s", exc)
            _CLIENT = None
        _INIT_DONE = True
        return _CLIENT


def gemini_cost(model: str, usage: Any) -> Optional[Dict[str, float]]:
    """Compute USD cost from a google-genai `usage_metadata` and our price table.
    Returns cost_details {input, output, total} or None if the model isn't priced."""
    try:
        price = settings.GEMINI_PRICE_PER_1M.get(model)
        if not price:
            return None
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        in_cost = in_tok / 1_000_000 * price["input"]
        out_cost = out_tok / 1_000_000 * price["output"]
        return {"input": in_cost, "output": out_cost, "total": in_cost + out_cost}
    except Exception:
        return None


def _usage_details(usage: Any) -> Optional[Dict[str, int]]:
    try:
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        total = int(getattr(usage, "total_token_count", 0) or (in_tok + out_tok))
        return {"input": in_tok, "output": out_tok, "total": total}
    except Exception:
        return None


def log_generation(
    model: str,
    tier: str,
    input_text: str,
    output_text: str,
    usage: Any = None,
    cost: Optional[Dict[str, float]] = None,
    name: str = "llm",
) -> None:
    """Record one LLM call as a `generation` observation (token usage + cost), nested under
    the current trace context. Best-effort: swallows all errors. No-op when disabled."""
    client = get_langfuse()
    if client is None:
        return
    usage_details = _usage_details(usage) if usage is not None else None
    try:
        # v3 recommended API; fall back to the (deprecated) start_generation on older SDKs.
        if hasattr(client, "start_observation"):
            gen = client.start_observation(
                name=name, as_type="generation", model=model, input=input_text,
                metadata={"tier": tier}, usage_details=usage_details, cost_details=cost,
            )
            gen.update(output=output_text)
        else:
            gen = client.start_generation(
                name=name, model=model, input=input_text, metadata={"tier": tier},
                usage_details=usage_details, cost_details=cost,
            )
            gen.update(output=output_text)
        gen.end()
    except Exception as exc:  # never let observability break a generation
        logger.debug("Langfuse log_generation failed: %s", exc)


def langgraph_callbacks() -> List[Any]:
    """LangGraph callback handlers to attach to the run config (one span per graph node).
    Empty list when disabled — safe to always spread into config['callbacks']."""
    if get_langfuse() is None:
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception as exc:
        logger.debug("Langfuse CallbackHandler unavailable: %s", exc)
        return []


class _TraceHandle:
    """Thin handle over a Langfuse root span with best-effort update/score. The No-op variant
    (client is None) lets callers keep a single code path whether or not tracing is on."""

    def __init__(self, client: Any = None, span: Any = None):
        self._client = client
        self._span = span

    def update(self, output: Any = None, metadata: Optional[Dict[str, Any]] = None, level: Optional[str] = None) -> None:
        if self._span is None:
            return
        try:
            kwargs: Dict[str, Any] = {}
            if output is not None:
                kwargs["output"] = output
            if metadata is not None:
                kwargs["metadata"] = metadata
            if level is not None:
                kwargs["level"] = level
            self._span.update_trace(**kwargs)
        except Exception as exc:
            logger.debug("Langfuse trace update failed: %s", exc)

    def score(self, name: str, value: float, comment: Optional[str] = None) -> None:
        if self._span is None or self._client is None:
            return
        try:
            trace_id = getattr(self._span, "trace_id", None)
            self._client.create_score(name=name, value=value, trace_id=trace_id, comment=comment)
        except Exception as exc:
            logger.debug("Langfuse score failed: %s", exc)


@contextmanager
def observe_query(name: str, input_text: str, metadata: Optional[Dict[str, Any]] = None):
    """Context manager yielding a _TraceHandle for one user query (the trace root).
    Yields a No-op handle when tracing is disabled, so the caller has one code path."""
    client = get_langfuse()
    span_cm = None
    if client is not None:
        try:
            span_cm = client.start_as_current_span(name=name, input=input_text)
        except Exception as exc:
            logger.debug("Langfuse root span unavailable: %s", exc)
            span_cm = None

    if span_cm is None:
        yield _TraceHandle()
        return

    with span_cm as span:
        handle = _TraceHandle(client, span)
        if metadata:
            handle.update(metadata=metadata)
        yield handle


def flush() -> None:
    """Force-flush queued events (use at the end of batch/eval runs, not the live path)."""
    client = get_langfuse()
    if client is None:
        return
    try:
        client.flush()
    except Exception as exc:
        logger.debug("Langfuse flush failed: %s", exc)
