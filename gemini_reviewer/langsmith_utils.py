"""
LangSmith observability helpers.

All agent LLM calls and tool executions route through ``traced`` /
``trace_context`` so that a run appears in LangSmith with:
- tool name, inputs, outputs
- latency (seconds)
- token usage per step (when the caller reports it via ``report_tokens``)
- a ``pr:<owner>/<repo>#<n>`` tag for filtering

Tracing is a no-op unless ``ENABLE_LANGSMITH`` (or ``LANGSMITH_TRACING``) is
truthy, so imports stay cheap in local/test runs.
"""

from __future__ import annotations

import functools
import logging
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterable, List, Optional


logger = logging.getLogger(__name__)


# ---- global per-run context -------------------------------------------------

# Tags and metadata that should attach to every child span of the current
# review (PR number, repo, model, strategy). Set by ``pr_run_context``.
_pr_tags: ContextVar[List[str]] = ContextVar("_pr_tags", default=[])
_pr_metadata: ContextVar[Dict[str, Any]] = ContextVar("_pr_metadata", default={})


def _to_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def is_langsmith_enabled() -> bool:
    """Return True when LangSmith tracing is explicitly enabled."""
    return _to_bool(os.environ.get("ENABLE_LANGSMITH", "false")) or _to_bool(
        os.environ.get("LANGSMITH_TRACING", "false")
    )


def get_langsmith_project_name() -> str:
    """Get LangSmith project name from environment."""
    return os.environ.get("LANGSMITH_PROJECT", "gemini-ai-code-reviewer")


@contextmanager
def pr_run_context(
    *,
    owner: str,
    repo: str,
    pull_number: int,
    model: str,
    strategy: Optional[str] = None,
):
    """Attach PR identifiers as tags + metadata to every trace inside this block."""
    tag = f"pr:{owner}/{repo}#{pull_number}"
    tags = [tag]
    if strategy:
        tags.append(f"strategy:{strategy}")
    tags.append(f"model:{model}")

    meta = {
        "pr_owner": owner,
        "pr_repo": repo,
        "pr_number": pull_number,
        "model": model,
    }
    if strategy:
        meta["strategy"] = strategy

    tags_token = _pr_tags.set(tags)
    meta_token = _pr_metadata.set(meta)
    try:
        yield
    finally:
        _pr_tags.reset(tags_token)
        _pr_metadata.reset(meta_token)


def _current_tags(extra: Optional[List[str]]) -> List[str]:
    base = list(_pr_tags.get() or [])
    if extra:
        base.extend(extra)
    return base


def _current_metadata(extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    base = dict(_pr_metadata.get() or {})
    if extra:
        base.update(extra)
    return base


# ---- core tracing primitives ------------------------------------------------


@contextmanager
def trace_context(
    name: str,
    run_type: str = "chain",
    *,
    inputs: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
):
    """Context manager that opens a LangSmith span when enabled.

    Merges PR-scoped tags/metadata from ``pr_run_context`` so callers don't
    have to re-pass them at every call site.
    """
    merged_tags = _current_tags(tags)
    merged_meta = _current_metadata(metadata)

    if not is_langsmith_enabled():
        # Still track latency even when tracing is off — callers rely on it
        # for logging / cost accounting.
        start = time.perf_counter()
        try:
            yield _LocalSpan(name=name, metadata=merged_meta)
        finally:
            elapsed = time.perf_counter() - start
            logger.debug("trace %s (untraced): %.3fs", name, elapsed)
        return

    try:
        from langsmith.run_helpers import trace as _trace
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("LangSmith tracing disabled due to setup error: %s", exc)
        yield _LocalSpan(name=name, metadata=merged_meta)
        return

    span_cm = _trace(
        name=name,
        run_type=run_type,
        project_name=get_langsmith_project_name(),
        inputs=inputs or {},
        metadata=merged_meta,
        tags=merged_tags,
    )
    start = time.perf_counter()
    with span_cm as run_tree:
        span = _LocalSpan(name=name, run_tree=run_tree, metadata=merged_meta)
        try:
            yield span
        finally:
            elapsed = time.perf_counter() - start
            if run_tree is not None:
                try:
                    # Finalize outputs + token usage on the run tree.
                    extra_outputs = {"latency_s": elapsed, **span.extra_outputs}
                    if span.outputs is not None:
                        run_tree.end(outputs={**span.outputs, **extra_outputs})
                    else:
                        run_tree.end(outputs=extra_outputs)
                except Exception as exc:  # pragma: no cover
                    logger.debug("failed to end run tree cleanly: %s", exc)


class _LocalSpan:
    """Minimal span wrapper shared by traced + non-traced paths."""

    def __init__(
        self,
        name: str,
        run_tree: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.name = name
        self._run_tree = run_tree
        self.metadata = metadata or {}
        self.outputs: Optional[Dict[str, Any]] = None
        self.extra_outputs: Dict[str, Any] = {}

    def set_outputs(self, outputs: Dict[str, Any]) -> None:
        self.outputs = outputs

    def report_tokens(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: Optional[int] = None,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Record token / cost numbers for the active span."""
        total = total_tokens if total_tokens is not None else prompt_tokens + completion_tokens
        self.extra_outputs.update(
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total,
            }
        )
        if cost_usd is not None:
            self.extra_outputs["cost_usd"] = cost_usd


# ---- decorator sugar for tool functions -------------------------------------


def traced(run_type: str = "tool", *, name: Optional[str] = None):
    """Decorator that wraps a tool/function in a LangSmith span.

    The wrapped callable's positional + keyword args land as the span inputs
    (minus anything unserializable), and its return value is recorded as
    ``outputs.result``. Exceptions are logged and re-raised.
    """

    def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        span_name = name or f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        def _wrapper(*args, **kwargs):
            safe_inputs = _safe_inputs(func, args, kwargs)
            with trace_context(span_name, run_type=run_type, inputs=safe_inputs) as span:
                try:
                    result = func(*args, **kwargs)
                except Exception as exc:
                    span.set_outputs({"error": repr(exc)})
                    raise
                span.set_outputs({"result": _truncate_for_trace(result)})
                return result

        _wrapper.__langsmith_traced__ = True  # type: ignore[attr-defined]
        return _wrapper

    return _decorator


def _safe_inputs(func: Callable[..., Any], args: Iterable[Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Build a JSON-ish input dict, skipping ``self``/``cls`` and unserializables."""
    import inspect

    try:
        sig = inspect.signature(func)
        bound = sig.bind_partial(*args, **kwargs)
        raw = dict(bound.arguments)
    except (TypeError, ValueError):
        raw = {"args": list(args), "kwargs": dict(kwargs)}
    raw.pop("self", None)
    raw.pop("cls", None)
    return {k: _truncate_for_trace(v) for k, v in raw.items()}


def _truncate_for_trace(value: Any, max_chars: int = 2000) -> Any:
    """LangSmith UI dislikes giant payloads; trim strings defensively."""
    if isinstance(value, str) and len(value) > max_chars:
        return value[:max_chars] + f"...[truncated {len(value) - max_chars} chars]"
    if isinstance(value, (list, tuple)) and len(value) > 50:
        return list(value[:50]) + [f"...[truncated {len(value) - 50} items]"]
    return value
