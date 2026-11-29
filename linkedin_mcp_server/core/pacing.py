"""Hard limits for tool calls that walk more than one LinkedIn page.

A paged search or a scrolled list costs LinkedIn one request per page or
batch, so one call can spend in seconds what a person spends minutes on. Every
walk goes through the process-wide :class:`PagingGuard`, which owns four rules
that hold across calls for the life of the process:

- **Pacing.** A randomized multi-second gap before every page load and every
  scroll batch, measured from the previous one, so back-to-back calls are paced
  like the pages inside one call.
- **Budgets.** Rolling hourly and daily ceilings on page loads and on scroll
  batches. A call that would exceed one is refused before it touches the
  browser.
- **Back-off.** A 429 or 999 seen during a walk stops it and refuses further
  walks for :data:`THROTTLE_COOLDOWN_SECONDS`, or for LinkedIn's own
  ``Retry-After`` when that is longer.
- **Halt.** A checkpoint, CAPTCHA, sign-in wall or restriction met during a
  walk refuses every further walk for :data:`BARRIER_HALT_SECONDS`. It is never
  retried through: only a person can clear one, and a restart of the server is
  the operator's way of saying they have.

Pacing and budgets are kept in memory, per process. The halt and the cooldown
are also written to ``paging-guard.json`` in the auth root, one level above
``USER_DATA_DIR``, so a crash restart or a second process on the same profile
honours them too. Deleting that file is the operator's override, once a person
has cleared the challenge on linkedin.com.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import math
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import throttle
from .exceptions import (
    AccountRestrictedError,
    AuthenticationError,
    LinkedInOperationError,
    RateLimitError,
)

logger = logging.getLogger(__name__)

LoadKind = Literal["page", "scroll"]

#: Ceiling on result pages one search call may read. The default is one page,
#: which costs exactly what a search cost before paging existed.
MAX_SEARCH_PAGES_PER_CALL = 5
DEFAULT_SEARCH_PAGES = 1

#: Ceiling on scroll batches one list call may load. LinkedIn appends about ten
#: sent or twenty received invitations per batch (measured).
MAX_SCROLLS_PER_CALL = 30

#: Randomized gap before each page load and each scroll batch, in seconds.
PAGE_GAP_SECONDS = (4.0, 9.0)
SCROLL_GAP_SECONDS = (2.0, 4.5)

#: Rolling budgets. Page loads and scroll batches are counted apart: a batch
#: is one background request, a page load is a document and everything on it.
BUDGETS: dict[LoadKind, tuple[tuple[int, float], ...]] = {
    "page": ((60, 3600.0), (300, 86400.0)),
    "scroll": ((120, 3600.0), (600, 86400.0)),
}

THROTTLE_COOLDOWN_SECONDS = 15 * 60
#: A page that rendered only LinkedIn's chrome with no 429/999 recorded is
#: probably throttling but may be a slow render: a shorter pause, no retry.
SOFT_COOLDOWN_SECONDS = 2 * 60
STATE_FILE_NAME = "paging-guard.json"
#: Matches the repository's own live-check rule: on a login challenge, a
#: CAPTCHA or a rate-limit page, stop for 24 hours.
BARRIER_HALT_SECONDS = 24 * 3600


class PagingRefusedError(LinkedInOperationError):
    """A walk was refused before it touched LinkedIn. Waiting is the remedy."""

    def __init__(self, message: str, retry_after: int):
        super().__init__(message)
        self.retry_after = retry_after


class PagingHaltedError(LinkedInOperationError):
    """A walk met a checkpoint, CAPTCHA or sign-in wall and stopped there.

    Deliberately not an ``AuthenticationError``: every tool routes that class
    into ``handle_auth_error``, which retires the session state and opens a
    login window, and a walk that met a challenge must not take any further
    action of its own on the account. A person decides what happens next.
    """

    def __init__(self, barrier: str):
        super().__init__(
            f"LinkedIn showed {barrier} while paging. The call stopped there "
            "without retrying, and paging is halted for this server for 24 "
            "hours. Open LinkedIn in your own browser on this account and "
            "clear it, then restart the server (and run --login if LinkedIn "
            "signed the session out)."
        )
        self.barrier = barrier


def halt_on_barrier(guard: PagingGuard, exc: BaseException) -> None:
    """Record what LinkedIn refused during a walk, and raise the walk's error.

    Called from an ``except`` block around every navigation and read a walk
    makes. Returns only for an exception that is none of LinkedIn's refusals,
    which the caller then re-raises unchanged.
    """
    if isinstance(exc, AccountRestrictedError):
        guard.note_barrier("an account restriction")
        raise exc
    if isinstance(exc, AuthenticationError):
        barrier = "a checkpoint, CAPTCHA or sign-in wall"
        guard.note_barrier(barrier)
        raise PagingHaltedError(barrier) from exc
    if isinstance(exc, RateLimitError):
        guard.note_throttled(getattr(exc, "suggested_wait_time", None))
        raise exc


def _default_state_path() -> Path | None:
    """``paging-guard.json`` in the configured auth root, or None without one."""
    try:
        # Lazy: the auth root comes from configuration, and the session-state
        # module is heavier than anything else this leaf module loads.
        from linkedin_mcp_server.session_state import auth_root_dir

        return auth_root_dir() / STATE_FILE_NAME
    except Exception:
        logger.debug("No auth root for the paging guard state", exc_info=True)
        return None


def _no_state_path() -> Path | None:
    return None


async def _sleep(seconds: float) -> None:
    # Looked up per call rather than bound at import, so a test or trace that
    # replaces asyncio.sleep sees the guard's pauses too.
    await asyncio.sleep(seconds)


@dataclass
class PagingGuard:
    """Process-wide pacing, budgets, back-off and halt for page walks."""

    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], Awaitable[None]] = _sleep
    rng: random.Random = field(default_factory=random.SystemRandom)
    #: Where the halt and cooldown persist; returns None to keep them in memory.
    state_path: Callable[[], Path | None] = _default_state_path
    wall: Callable[[], float] = time.time
    _loads: dict[LoadKind, deque[float]] = field(
        default_factory=lambda: {"page": deque(), "scroll": deque()}
    )
    _last_load: float | None = None
    _cooldown_until: float = 0.0
    _halted_until: float = 0.0
    _halt_reason: str | None = None

    def preflight(self, kind: LoadKind = "page", count: int = 1) -> None:
        """Refuse now, before any browser work, a walk that cannot proceed.

        Raises:
            PagingRefusedError: While halted, cooling down, or when *count*
                more loads of *kind* would exceed a rolling budget.
        """
        self._load_state()
        now = self.clock()
        if now < self._halted_until:
            raise PagingRefusedError(
                f"Paging is halted because LinkedIn showed {self._halt_reason}. "
                "Nothing will page until a person has opened LinkedIn in a "
                "browser and cleared it, and then deleted "
                f"{self._state_label()} (or until the halt expires).",
                retry_after=math.ceil(self._halted_until - now),
            )
        if now < self._cooldown_until:
            wait = math.ceil(self._cooldown_until - now)
            raise PagingRefusedError(
                "LinkedIn throttled this session during an earlier paged call "
                f"(HTTP 429/999). Paging is paused for {wait} more seconds.",
                retry_after=wait,
            )
        for limit, window in BUDGETS[kind]:
            recent = self._recent(kind, window, now)
            if recent + count > limit:
                oldest = self._loads[kind][-recent] if recent else now
                wait = max(1, math.ceil(oldest + window - now))
                label = "hour" if window <= 3600 else "day"
                raise PagingRefusedError(
                    f"The paging budget of {limit} {kind} loads per {label} is "
                    f"spent ({recent} used). Try again in {wait} seconds.",
                    retry_after=wait,
                )

    async def before_load(self, kind: LoadKind) -> None:
        """Wait out the randomized gap, then record one load of *kind*.

        Raises:
            PagingRefusedError: As :meth:`preflight`, re-checked per load so a
                budget spent mid-walk stops the walk.
        """
        self.preflight(kind)
        low, high = PAGE_GAP_SECONDS if kind == "page" else SCROLL_GAP_SECONDS
        gap = self.rng.uniform(low, high)
        if self._last_load is not None:
            wait = self._last_load + gap - self.clock()
            if wait > 0:
                await self.sleep(wait)
        now = self.clock()
        self._last_load = now
        self._loads[kind].append(now)

    def note_throttled(
        self, retry_after: int | None = None, *, evidence: bool = True
    ) -> None:
        """Back off after LinkedIn answered 429 or 999.

        The longest of the floor, *retry_after* and the ``Retry-After`` the
        refused response itself carried during this call, so a rate-limit
        page whose own wait is shorter cannot shorten LinkedIn's.
        """
        floor = THROTTLE_COOLDOWN_SECONDS if evidence else SOFT_COOLDOWN_SECONDS
        seconds = max(floor, retry_after or 0, throttle.throttled_retry_after() or 0)
        self._cooldown_until = max(self._cooldown_until, self.clock() + seconds)
        self._save_state()
        logger.warning("Paging paused for %ds after LinkedIn throttled", seconds)

    def note_barrier(self, reason: str) -> None:
        """Halt every walk after a checkpoint, CAPTCHA, sign-in wall or restriction."""
        self._halted_until = self.clock() + BARRIER_HALT_SECONDS
        self._halt_reason = reason
        self._save_state()
        logger.warning("Paging halted for %ds: %s", BARRIER_HALT_SECONDS, reason)

    def _state_label(self) -> str:
        path = self.state_path()
        return str(path) if path is not None else "nothing (restart the server)"

    def _save_state(self) -> None:
        """Persist the halt and cooldown as wall-clock deadlines. Never raises."""
        path = self.state_path()
        if path is None:
            return
        offset = self.wall() - self.clock()
        state = {
            "halted_until": self._halted_until + offset if self._halt_reason else 0,
            "halt_reason": self._halt_reason,
            "cooldown_until": self._cooldown_until + offset,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as handle:
                json.dump(state, handle)
        except OSError:
            logger.warning("Could not persist the paging guard state", exc_info=True)

    def _load_state(self) -> None:
        """Adopt a persisted halt or cooldown that outlasts this process's own."""
        path = self.state_path()
        if path is None:
            return
        try:
            state = json.loads(path.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            logger.warning("Ignoring an unreadable paging guard state at %s", path)
            return
        if not isinstance(state, dict):
            return
        offset = self.clock() - self.wall()
        try:
            halted = float(state.get("halted_until") or 0) + offset
            cooldown = float(state.get("cooldown_until") or 0) + offset
        except (TypeError, ValueError):
            return
        if halted > self._halted_until:
            self._halted_until = halted
            self._halt_reason = str(state.get("halt_reason") or "a challenge")
        self._cooldown_until = max(self._cooldown_until, cooldown)

    def _recent(self, kind: LoadKind, window: float, now: float) -> int:
        loads = self._loads[kind]
        # The day window is the longest, so anything older than it is dead.
        longest = max(w for _, w in BUDGETS[kind])
        while loads and loads[0] <= now - longest:
            loads.popleft()
        return sum(1 for t in loads if t > now - window)


_guard = PagingGuard()


def paging_guard() -> PagingGuard:
    """The guard every page walk in this process shares."""
    return _guard


def reset_paging_guard_for_testing(guard: PagingGuard | None = None) -> PagingGuard:
    """Replace the shared guard; tests only."""
    global _guard
    _guard = guard if guard is not None else PagingGuard()
    return _guard
