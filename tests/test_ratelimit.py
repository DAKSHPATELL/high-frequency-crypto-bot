"""The persistent quota counter -- the piece that protects a 25/day budget."""
from __future__ import annotations

import json

import pytest

from quantlab.errors import QuotaExhaustedError, RateLimitError
from quantlab.ratelimit import RateLimiter


def make(tmp_path, **kwargs):
    defaults = dict(
        state_path=tmp_path / "quota.json",
        daily_limit=25,
        per_minute_limit=5,
        sleeper=lambda _s: None,
    )
    return RateLimiter(**{**defaults, **kwargs})


class TestDailyBudget:
    def test_counts_down(self, tmp_path):
        limiter = make(tmp_path)
        assert limiter.remaining_today == 25
        for _ in range(10):
            limiter.acquire()
        assert limiter.remaining_today == 15

    def test_raises_when_spent_without_calling_out(self, tmp_path):
        limiter = make(tmp_path, daily_limit=3)
        for _ in range(3):
            limiter.acquire()
        with pytest.raises(QuotaExhaustedError, match="daily budget spent"):
            limiter.acquire()

    def test_state_survives_a_restart(self, tmp_path):
        """Re-running a script must not silently reset the day's budget."""
        first = make(tmp_path)
        for _ in range(7):
            first.acquire()

        second = make(tmp_path)
        assert second.remaining_today == 18

    def test_day_rollover_resets(self, tmp_path):
        limiter = make(tmp_path, daily_limit=2)
        limiter.acquire()
        limiter.acquire()

        state = json.loads((tmp_path / "quota.json").read_text())
        state["day"] = "1999-01-01"
        (tmp_path / "quota.json").write_text(json.dumps(state))

        assert make(tmp_path, daily_limit=2).remaining_today == 2

    def test_refund_returns_budget(self, tmp_path):
        limiter = make(tmp_path)
        limiter.acquire()
        assert limiter.remaining_today == 24
        limiter.refund()
        assert limiter.remaining_today == 25

    def test_corrupt_state_file_is_survivable(self, tmp_path):
        (tmp_path / "quota.json").write_text("{not json")
        assert make(tmp_path).remaining_today == 25


class TestMinuteWindow:
    def test_sleeps_once_the_burst_limit_is_hit(self, tmp_path):
        slept = []
        clock = iter([0.0] * 40)
        limiter = make(
            tmp_path, per_minute_limit=2,
            sleeper=slept.append, clock=lambda: next(clock),
        )
        limiter.acquire()
        limiter.acquire()
        limiter.acquire()  # third call in the same window must wait

        assert len(slept) == 1
        assert slept[0] == pytest.approx(60.0)

    def test_refuses_to_wait_longer_than_max_wait(self, tmp_path):
        clock = iter([0.0] * 40)
        limiter = make(
            tmp_path, per_minute_limit=1, max_wait=5.0,
            sleeper=lambda _s: None, clock=lambda: next(clock),
        )
        limiter.acquire()
        with pytest.raises(RateLimitError, match="Per-minute limit"):
            limiter.acquire()

    def test_window_resets_after_sixty_seconds(self, tmp_path):
        # One clock read per acquire: two inside the window, the third past it.
        ticks = iter([0.0, 0.0, 61.0, 61.0])
        slept = []
        limiter = make(
            tmp_path, per_minute_limit=2,
            sleeper=slept.append, clock=lambda: next(ticks),
        )
        limiter.acquire()
        limiter.acquire()
        limiter.acquire()  # new window -> no sleep
        assert slept == []


def test_snapshot_reports_usable_numbers(tmp_path):
    limiter = make(tmp_path, daily_limit=25)
    limiter.acquire()
    snap = limiter.snapshot()
    assert snap["used_today"] == 1
    assert snap["remaining_today"] == 24
    assert snap["daily_limit"] == 25
