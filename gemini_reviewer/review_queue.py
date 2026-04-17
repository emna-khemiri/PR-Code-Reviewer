"""
Global concurrency limiter for PR reviews.

A single process may handle multiple PRs (webhook fan-in). This module gives
us one asyncio.Semaphore per event loop, sized from
``Config.performance.max_concurrent_reviews``, so we cap wall-clock
parallelism across Gemini + GitHub calls without relying on external infra.

Usage::

    async with acquire_review_slot(config):
        await run_review(...)
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import AsyncIterator, Dict, Optional

from .config import Config


logger = logging.getLogger(__name__)


# One semaphore per event loop. ``asyncio.Semaphore`` is bound to the loop it
# was created in; multiple loops (in tests, or on nested asyncio.run calls)
# must each get their own. Keyed by id(loop) to avoid cross-loop reuse.
_semaphores: Dict[int, asyncio.Semaphore] = {}
_lock = asyncio.Lock() if False else None  # noqa: F841 — sentinel; init in _get


def _get_semaphore(max_slots: int) -> asyncio.Semaphore:
    loop = asyncio.get_event_loop()
    key = id(loop)
    sem = _semaphores.get(key)
    if sem is None:
        sem = asyncio.Semaphore(max(1, max_slots))
        _semaphores[key] = sem
        logger.info("Initialized review queue: max_concurrent_reviews=%d", max_slots)
    return sem


@contextlib.asynccontextmanager
async def acquire_review_slot(config: Config) -> AsyncIterator[None]:
    """Block until a review slot is free, then run the inner work.

    Implemented as an async context manager so callers can ``async with`` it
    around the full review pipeline (queuing + tool calls + posting).
    """
    sem = _get_semaphore(config.performance.max_concurrent_reviews)
    waited = False
    if sem.locked():
        logger.info(
            "Review queue full (%d concurrent); waiting for a free slot",
            config.performance.max_concurrent_reviews,
        )
        waited = True
    async with sem:
        if waited:
            logger.info("Acquired review slot after queueing")
        yield


def reset_for_tests() -> None:
    """Wipe semaphores — used by test fixtures that swap loops."""
    _semaphores.clear()


def current_queue_depth(config: Optional[Config] = None) -> int:
    """Best-effort snapshot of the number of in-flight reviews.

    Returns 0 if the semaphore hasn't been created yet.
    """
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        return 0
    sem = _semaphores.get(id(loop))
    if sem is None:
        return 0
    cap = config.performance.max_concurrent_reviews if config else 3
    return cap - sem._value  # type: ignore[attr-defined]  # diagnostic only
