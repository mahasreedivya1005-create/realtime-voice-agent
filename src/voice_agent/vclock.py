"""A virtual-time asyncio event loop for fast, deterministic simulation.

When every task is blocked on a timer, the loop jumps its clock straight to the
next deadline instead of sleeping. ``asyncio.sleep``, ``wait_for`` and
``loop.time()`` all read the virtual clock, so a 5-minute conversation runs in
well under a second and every latency is exact for a given seed. Real I/O
(sockets, executor callbacks) is still polled, so it stays correct, just not
time-accelerated.
"""

from __future__ import annotations

import asyncio
import selectors
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


class _VirtualSelector(selectors.DefaultSelector):  # type: ignore[misc, valid-type]
    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def select(self, timeout: float | None = None):  # type: ignore[override]
        ready = super().select(0)
        if ready or timeout == 0:
            return ready
        if timeout is None:
            return super().select(None)
        self.now += timeout
        return []


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self._vselector = _VirtualSelector()
        super().__init__(selector=self._vselector)

    def time(self) -> float:
        return self._vselector.now


def run_virtual(coro: Coroutine[Any, Any, T]) -> T:
    """Run ``coro`` to completion on a fresh :class:`VirtualTimeLoop`."""
    loop = VirtualTimeLoop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            asyncio.set_event_loop(None)
            loop.close()
