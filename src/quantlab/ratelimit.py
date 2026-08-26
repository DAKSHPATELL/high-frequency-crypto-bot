"""Persistent rate limiting for Alpha Vantage.

The free tier allows 25 requests/day and 5 requests/minute. The daily budget
is the binding constraint, and it must survive process restarts -- otherwise
re-running a script three times silently burns the whole day's quota. State is
therefore kept in a small JSON file, not in memory.

Day boundaries are UTC, which is what Alpha Vantage documents.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from quantlab.errors import QuotaExhaustedError, RateLimitError

_SCHEMA = 1


def _utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


@dataclass
class QuotaState:
    """On-disk counter state.

    Only the daily count is persisted. The per-minute window is tracked in
    memory: it is keyed to a monotonic clock, which is not comparable across
    process restarts, so writing it to disk would be meaningless at best.
    """

    schema: int = _SCHEMA
    day: str = ""
    day_count: int = 0

    @classmethod
    def from_dict(cls, raw: dict) -> QuotaState:
        if raw.get("schema") != _SCHEMA:
            return cls(day=_utc_day())
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})


class RateLimiter:
    """Enforces a per-minute burst limit and a persistent per-day budget.

    ``acquire()`` blocks for at most ``max_wait`` seconds to satisfy the
    per-minute limit, and raises immediately when the daily budget is spent --
    waiting hours for a day rollover is never the useful behaviour.
    """

    def __init__(
        self,
        state_path: Path,
        daily_limit: int = 25,
        per_minute_limit: int = 5,
        max_wait: float = 75.0,
        sleeper=time.sleep,
        clock=time.monotonic,
    ) -> None:
        self.state_path = Path(state_path)
        self.daily_limit = daily_limit
        self.per_minute_limit = per_minute_limit
        self.max_wait = max_wait
        self._sleep = sleeper
        self._clock = clock
        self._lock = threading.Lock()
        self._state = self._read()
        # None (not 0.0) marks "no window open" -- a monotonic clock legitimately
        # returns 0.0, so a numeric sentinel would silently disable the limit.
        self._minute_start: float | None = None
        self._minute_count = 0

    # ---------------------------------------------------------------- state

    def _read(self) -> QuotaState:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return QuotaState(day=_utc_day())
        state = QuotaState.from_dict(raw)
        if not state.day:
            state.day = _utc_day()
        return state

    def _write(self) -> None:
        """Atomic write so a crash mid-save cannot corrupt the counter."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.state_path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(asdict(self._state), handle, indent=2)
            os.replace(tmp, self.state_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _roll_day(self) -> None:
        today = _utc_day()
        if self._state.day != today:
            self._state.day = today
            self._state.day_count = 0

    # --------------------------------------------------------------- public

    @property
    def remaining_today(self) -> int:
        with self._lock:
            self._roll_day()
            return max(0, self.daily_limit - self._state.day_count)

    def snapshot(self) -> dict:
        """Human-readable quota status, for the ``quota`` CLI command."""
        with self._lock:
            self._roll_day()
            return {
                "day": self._state.day,
                "used_today": self._state.day_count,
                "daily_limit": self.daily_limit,
                "remaining_today": max(0, self.daily_limit - self._state.day_count),
                "per_minute_limit": self.per_minute_limit,
            }

    def acquire(self, cost: int = 1) -> None:
        """Reserve ``cost`` requests, blocking briefly for the minute window.

        Raises ``QuotaExhaustedError`` if the daily budget cannot cover the
        call, and ``RateLimitError`` if the per-minute wait would exceed
        ``max_wait``.
        """
        with self._lock:
            self._roll_day()

            if self._state.day_count + cost > self.daily_limit:
                raise QuotaExhaustedError(
                    f"Alpha Vantage daily budget spent: "
                    f"{self._state.day_count}/{self.daily_limit} used on "
                    f"{self._state.day} (UTC). Cached data still works; the "
                    f"budget resets at 00:00 UTC.",
                    retry_after=None,
                )

            now = self._clock()
            if self._minute_start is None or (now - self._minute_start) >= 60.0:
                self._minute_start = now
                self._minute_count = 0
            elif self._minute_count + cost > self.per_minute_limit:
                wait = 60.0 - (now - self._minute_start)
                if wait > self.max_wait:
                    raise RateLimitError(
                        f"Per-minute limit reached; would need to wait "
                        f"{wait:.1f}s (max_wait={self.max_wait}s).",
                        retry_after=wait,
                    )
                self._sleep(wait)
                self._minute_start = self._clock()
                self._minute_count = 0

            self._minute_count += cost
            self._state.day_count += cost
            self._write()

    def refund(self, cost: int = 1) -> None:
        """Give budget back when a reserved request never reached the wire."""
        with self._lock:
            self._state.day_count = max(0, self._state.day_count - cost)
            self._minute_count = max(0, self._minute_count - cost)
            self._write()
