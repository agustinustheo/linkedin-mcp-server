"""The paging guard's four rules: pacing, budgets, back-off and halt."""

from __future__ import annotations

import random

import pytest

from linkedin_mcp_server.core import pacing
from linkedin_mcp_server.core.exceptions import (
    AccountRestrictedError,
    AuthenticationError,
    RateLimitError,
)
from linkedin_mcp_server.core.pacing import (
    BARRIER_HALT_SECONDS,
    PAGE_GAP_SECONDS,
    SCROLL_GAP_SECONDS,
    THROTTLE_COOLDOWN_SECONDS,
    PagingGuard,
    PagingHaltedError,
    PagingRefusedError,
    halt_on_barrier,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 10_000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _guard(clock: _Clock) -> PagingGuard:
    # The wall clock follows the fake one, so persisted deadlines agree.
    return PagingGuard(
        clock=clock.monotonic,
        sleep=clock.sleep,
        rng=random.Random(7),
        wall=clock.monotonic,
    )


async def test_the_first_load_waits_for_nothing_and_the_next_waits_a_random_gap():
    clock = _Clock()
    guard = _guard(clock)

    await guard.before_load("page")
    assert clock.slept == []

    await guard.before_load("page")
    assert len(clock.slept) == 1
    assert PAGE_GAP_SECONDS[0] <= clock.slept[0] <= PAGE_GAP_SECONDS[1]


async def test_the_gap_counts_from_the_last_load_not_from_the_call():
    clock = _Clock()
    guard = _guard(clock)
    await guard.before_load("page")
    clock.now += 2.0  # a call that already spent two seconds elsewhere

    await guard.before_load("page")

    assert PAGE_GAP_SECONDS[0] - 2.0 <= clock.slept[0] <= PAGE_GAP_SECONDS[1] - 2.0


async def test_a_load_after_a_long_idle_is_not_delayed():
    clock = _Clock()
    guard = _guard(clock)
    await guard.before_load("page")
    clock.now += 60.0

    await guard.before_load("page")

    assert clock.slept == []


async def test_scroll_batches_use_the_shorter_gap():
    clock = _Clock()
    guard = _guard(clock)
    await guard.before_load("page")

    for _ in range(20):
        await guard.before_load("scroll")

    assert all(SCROLL_GAP_SECONDS[0] <= s <= SCROLL_GAP_SECONDS[1] for s in clock.slept)


async def test_gaps_are_randomized():
    clock = _Clock()
    guard = _guard(clock)
    for _ in range(6):
        await guard.before_load("page")

    assert len(set(round(s, 3) for s in clock.slept)) > 1


async def test_the_hourly_page_budget_refuses_with_the_wait_until_a_slot_frees():
    clock = _Clock()
    guard = _guard(clock)
    hourly = pacing.BUDGETS["page"][0][0]
    for _ in range(hourly):
        await guard.before_load("page")

    with pytest.raises(PagingRefusedError) as refused:
        guard.preflight("page")

    assert "per hour" in str(refused.value)
    assert 0 < refused.value.retry_after <= 3600
    # The oldest load leaving the window frees one slot again.
    clock.now += refused.value.retry_after + 1
    guard.preflight("page")


async def test_a_budget_spent_mid_walk_stops_the_walk():
    clock = _Clock()
    guard = _guard(clock)
    hourly = pacing.BUDGETS["page"][0][0]
    for _ in range(hourly):
        await guard.before_load("page")

    with pytest.raises(PagingRefusedError):
        await guard.before_load("page")


async def test_a_throttle_pauses_every_later_walk_for_the_cooldown():
    clock = _Clock()
    guard = _guard(clock)

    guard.note_throttled()

    with pytest.raises(PagingRefusedError) as refused:
        guard.preflight("page")
    assert "429/999" in str(refused.value)
    assert refused.value.retry_after == THROTTLE_COOLDOWN_SECONDS
    clock.now += THROTTLE_COOLDOWN_SECONDS + 1
    guard.preflight("page")


async def test_linkedins_retry_after_wins_when_longer_than_the_cooldown():
    clock = _Clock()
    guard = _guard(clock)

    guard.note_throttled(retry_after=THROTTLE_COOLDOWN_SECONDS * 3)

    with pytest.raises(PagingRefusedError) as refused:
        guard.preflight("scroll")
    assert refused.value.retry_after == THROTTLE_COOLDOWN_SECONDS * 3


async def test_a_barrier_halts_every_walk_for_a_day():
    clock = _Clock()
    guard = _guard(clock)

    guard.note_barrier("a checkpoint")

    for kind in ("page", "scroll"):
        with pytest.raises(PagingRefusedError) as refused:
            guard.preflight(kind)
        assert "a checkpoint" in str(refused.value)
    clock.now += BARRIER_HALT_SECONDS - 1
    with pytest.raises(PagingRefusedError):
        guard.preflight("page")
    clock.now += 2
    guard.preflight("page")


def test_a_challenge_becomes_a_halt_and_never_an_authentication_error():
    """An AuthenticationError would start a login; a halt starts nothing."""
    guard = PagingGuard()

    with pytest.raises(PagingHaltedError) as halted:
        halt_on_barrier(guard, AuthenticationError("checkpoint"))

    assert not isinstance(halted.value, AuthenticationError)
    assert isinstance(halted.value.__cause__, AuthenticationError)
    assert "without retrying" in str(halted.value)
    with pytest.raises(PagingRefusedError):
        guard.preflight("page")


def test_a_restriction_halts_and_keeps_its_own_error():
    guard = PagingGuard()
    restriction = AccountRestrictedError()

    with pytest.raises(AccountRestrictedError) as raised:
        halt_on_barrier(guard, restriction)

    assert raised.value is restriction
    with pytest.raises(PagingRefusedError):
        guard.preflight("page")


def test_a_rate_limit_page_pauses_and_keeps_its_own_error():
    guard = PagingGuard()

    with pytest.raises(RateLimitError):
        halt_on_barrier(guard, RateLimitError("slow down", suggested_wait_time=30))

    with pytest.raises(PagingRefusedError) as refused:
        guard.preflight("page")
    # LinkedIn's thirty seconds is shorter than the floor, which wins.
    assert refused.value.retry_after == THROTTLE_COOLDOWN_SECONDS


def test_the_responses_own_retry_after_outlasts_a_shorter_page_wait():
    from linkedin_mcp_server.core import throttle

    throttle._record(
        type(
            "R",
            (),
            {
                "status": 429,
                "url": "https://www.linkedin.com/voyager/x",
                "headers": {"retry-after": "7200"},
                "request": None,
            },
        )()
    )
    guard = PagingGuard()

    with pytest.raises(RateLimitError):
        halt_on_barrier(guard, RateLimitError("slow down", suggested_wait_time=30))

    with pytest.raises(PagingRefusedError) as refused:
        guard.preflight("page")
    assert refused.value.retry_after == 7200


def test_any_other_error_passes_through_without_touching_the_guard():
    guard = PagingGuard()

    halt_on_barrier(guard, ValueError("not LinkedIn's refusal"))

    guard.preflight("page")


def test_a_halt_survives_a_restart_and_reaches_another_process(tmp_path):
    state = tmp_path / "paging-guard.json"
    first = PagingGuard(state_path=lambda: state)

    first.note_barrier("a checkpoint")

    # A fresh guard is what a restarted or second server process starts with.
    second = PagingGuard(state_path=lambda: state)
    with pytest.raises(PagingRefusedError) as refused:
        second.preflight("page")
    assert "a checkpoint" in str(refused.value)
    assert str(state) in str(refused.value)
    assert refused.value.retry_after > BARRIER_HALT_SECONDS - 60
    assert state.stat().st_mode & 0o777 == 0o600


def test_a_cooldown_survives_a_restart(tmp_path):
    state = tmp_path / "paging-guard.json"
    PagingGuard(state_path=lambda: state).note_throttled()

    with pytest.raises(PagingRefusedError):
        PagingGuard(state_path=lambda: state).preflight("page")


def test_deleting_the_state_file_is_the_override(tmp_path):
    state = tmp_path / "paging-guard.json"
    PagingGuard(state_path=lambda: state).note_barrier("a checkpoint")

    state.unlink()

    PagingGuard(state_path=lambda: state).preflight("page")


def test_an_unreadable_state_file_is_ignored(tmp_path):
    state = tmp_path / "paging-guard.json"
    state.write_text("{not json")

    PagingGuard(state_path=lambda: state).preflight("page")


def test_a_chrome_only_page_without_a_429_pauses_briefly():
    clock = _Clock()
    guard = _guard(clock)

    guard.note_throttled(evidence=False)

    with pytest.raises(PagingRefusedError) as refused:
        guard.preflight("page")
    assert refused.value.retry_after == pacing.SOFT_COOLDOWN_SECONDS


def test_the_longest_retry_after_of_the_call_wins_over_a_later_bare_refusal():
    from linkedin_mcp_server.core import throttle

    def refuse(headers: dict[str, str]) -> None:
        throttle._record(
            type(
                "R",
                (),
                {
                    "status": 429,
                    "url": "https://www.linkedin.com/voyager/x",
                    "headers": headers,
                    "request": None,
                },
            )()
        )

    refuse({"retry-after": "7200"})
    refuse({})
    refuse({"retry-after": "60"})
    guard = PagingGuard(state_path=lambda: None)

    guard.note_throttled()

    with pytest.raises(PagingRefusedError) as refused:
        guard.preflight("page")
    assert refused.value.retry_after == 7200


async def test_spent_budgets_survive_a_restart(tmp_path):
    state = tmp_path / "paging-guard.json"
    clock = _Clock()
    first = PagingGuard(
        clock=clock.monotonic,
        sleep=clock.sleep,
        wall=clock.monotonic,
        state_path=lambda: state,
    )
    for _ in range(pacing.BUDGETS["page"][0][0]):
        await first.before_load("page")

    second = PagingGuard(
        clock=clock.monotonic,
        sleep=clock.sleep,
        wall=clock.monotonic,
        state_path=lambda: state,
    )
    with pytest.raises(PagingRefusedError, match="per hour"):
        second.preflight("page")


async def test_the_gap_since_the_last_load_survives_a_restart(tmp_path):
    state = tmp_path / "paging-guard.json"
    clock = _Clock()
    first = PagingGuard(
        clock=clock.monotonic,
        sleep=clock.sleep,
        wall=clock.monotonic,
        state_path=lambda: state,
    )
    await first.before_load("page")

    second = PagingGuard(
        clock=clock.monotonic,
        sleep=clock.sleep,
        wall=clock.monotonic,
        state_path=lambda: state,
        rng=random.Random(1),
    )
    second.preflight("page")
    await second.before_load("page")

    assert clock.slept and PAGE_GAP_SECONDS[0] <= clock.slept[-1] <= PAGE_GAP_SECONDS[1]


def test_deleting_the_state_file_unblocks_the_running_server(tmp_path):
    state = tmp_path / "paging-guard.json"
    guard = PagingGuard(state_path=lambda: state)
    guard.note_barrier("a checkpoint")
    with pytest.raises(PagingRefusedError):
        guard.preflight("page")

    state.unlink()

    guard.preflight("page")


def test_another_process_cannot_shorten_a_halt(tmp_path):
    state = tmp_path / "paging-guard.json"
    PagingGuard(state_path=lambda: state).note_barrier("a checkpoint")

    # A second process that never saw the halt writes its own cooldown.
    PagingGuard(state_path=lambda: state).note_throttled()

    with pytest.raises(PagingRefusedError, match="a checkpoint"):
        PagingGuard(state_path=lambda: state).preflight("page")


async def test_the_pause_check_ignores_spent_budgets_but_not_a_halt():
    clock = _Clock()
    guard = _guard(clock)
    for _ in range(pacing.BUDGETS["page"][0][0]):
        await guard.before_load("page")

    guard.check_pause()  # budgets are for walks; other tools still run

    guard.note_barrier("a checkpoint")
    with pytest.raises(PagingRefusedError):
        guard.check_pause()
