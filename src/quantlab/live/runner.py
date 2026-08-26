"""Live paper-trading loop.

Polls a provider on an interval, re-runs the strategy over the fresh history,
and rebalances a ``PaperBroker``. Every tick is appended to a JSONL log so a
session can be reconstructed afterwards.

The loop is quota-aware. On the Alpha Vantage free tier, one poll costs one
request out of 25 per day, which caps sustainable polling at roughly one call
per hour; ``check_budget`` computes that up front and says so rather than
letting a 60-second loop silently exhaust the day in under half an hour.
"""
from __future__ import annotations

import json
import signal
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantlab.errors import ProviderError, QuotaExhaustedError, RateLimitError
from quantlab.live.paper_broker import PaperBroker
from quantlab.strategies.base import Strategy


@dataclass
class BudgetCheck:
    """Whether a poll interval fits inside a provider's daily budget."""

    sustainable: bool
    polls_per_day: int
    budget: int | None
    min_interval_seconds: float | None
    message: str


def check_budget(poll_seconds: float, daily_limit: int | None, cost_per_poll: int = 1) -> BudgetCheck:
    """Compare the requested cadence against the provider's daily quota."""
    polls_per_day = int(86_400 // max(poll_seconds, 1))
    if daily_limit is None:
        return BudgetCheck(True, polls_per_day, None, None, "Provider has no daily cap.")

    needed = polls_per_day * cost_per_poll
    if needed <= daily_limit:
        return BudgetCheck(
            True, polls_per_day, daily_limit, None,
            f"{needed} requests/day needed, {daily_limit} available.",
        )

    min_interval = 86_400 / (daily_limit / cost_per_poll)
    return BudgetCheck(
        False, polls_per_day, daily_limit, min_interval,
        f"Polling every {poll_seconds:.0f}s needs {needed} requests/day but only "
        f"{daily_limit} are available. Minimum sustainable interval is "
        f"{min_interval / 60:.0f} min ({min_interval:.0f}s). For faster polling use "
        f"--provider ccxt, or upgrade the Alpha Vantage plan.",
    )


class LiveRunner:
    """Poll -> signal -> paper fill, on a loop."""

    def __init__(
        self,
        provider,
        strategy: Strategy,
        broker: PaperBroker | None = None,
        symbol: str = "BTC",
        market: str = "USD",
        interval: str = "1min",
        poll_seconds: float = 60.0,
        history_bars: int = 500,
        log_path: Path | None = None,
        max_ticks: int | None = None,
    ) -> None:
        self.provider = provider
        self.strategy = strategy
        self.broker = broker or PaperBroker()
        self.symbol, self.market, self.interval = symbol, market, interval
        self.poll_seconds, self.history_bars = poll_seconds, history_bars
        self.log_path = Path(log_path) if log_path else None
        self.max_ticks = max_ticks
        self._stop = False
        self.ticks = 0

    def _install_signal_handlers(self) -> None:
        def handler(_signum, _frame):
            print("\nStopping after this tick...", flush=True)
            self._stop = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass  # not on the main thread; Ctrl-C still raises

    def _log(self, record: dict) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def tick(self) -> dict:
        """One poll: fetch, decide, maybe fill. Returns the tick record."""
        frame = self.provider.fetch_ohlcv(
            symbol=self.symbol, market=self.market,
            interval=self.interval, limit=self.history_bars,
        )
        signals = self.strategy(frame)
        target = float(signals.iloc[-1])
        price = float(frame["close"].iloc[-1])
        now = datetime.now(timezone.utc)

        fill = self.broker.rebalance(target, price, now, reason=self.strategy.name)

        record = {
            "timestamp": now.isoformat(),
            "bar_time": frame.index[-1].isoformat(),
            "symbol": f"{self.symbol}/{self.market}",
            "price": price,
            "target_weight": target,
            "bars": len(frame),
            "fill": fill.to_dict() if fill else None,
            **self.broker.state(price),
        }
        self._log(record)
        return record

    def run(self) -> PaperBroker:
        """Loop until stopped, ``max_ticks`` is reached, or the quota runs out."""
        self._install_signal_handlers()

        limit = getattr(getattr(self.provider, "limiter", None), "daily_limit", None)
        budget = check_budget(self.poll_seconds, limit)
        print(f"[budget] {budget.message}")
        if not budget.sustainable:
            print("[budget] Raising poll interval to the sustainable minimum.")
            self.poll_seconds = budget.min_interval_seconds or self.poll_seconds

        print(
            f"[live] {self.strategy.name} on {self.symbol}/{self.market} "
            f"{self.interval} via {self.provider.name}, polling every {self.poll_seconds:.0f}s. "
            f"Ctrl-C to stop.\n"
        )

        while not self._stop:
            try:
                record = self.tick()
                self.ticks += 1
                marker = "FILL" if record["fill"] else "    "
                print(
                    f"{record['timestamp'][:19]} {marker} "
                    f"px={record['price']:>12,.2f} w={record['target_weight']:>+5.2f} "
                    f"equity={record['equity']:>12,.2f} pnl={record['return_pct']:>+7.3f}%",
                    flush=True,
                )
            except QuotaExhaustedError as exc:
                print(f"[quota] {exc}")
                break
            except RateLimitError as exc:
                wait = exc.retry_after or 60.0
                print(f"[rate-limit] {exc} -- sleeping {wait:.0f}s")
                time.sleep(wait)
                continue
            except ProviderError as exc:
                print(f"[error] {exc} -- retrying next tick")
            except Exception as exc:  # keep a long session alive through surprises
                print(f"[error] unexpected: {type(exc).__name__}: {exc}")

            if self.max_ticks is not None and self.ticks >= self.max_ticks:
                break
            if self._stop:
                break
            time.sleep(self.poll_seconds)

        print(f"\n[live] stopped after {self.ticks} ticks.")
        return self.broker

    def report(self, price: float | None = None) -> pd.DataFrame:
        """Fills as a DataFrame, for post-session inspection."""
        if not self.broker.fills:
            return pd.DataFrame(columns=["timestamp", "side", "quantity", "price", "fee", "reason"])
        return pd.DataFrame([f.to_dict() for f in self.broker.fills])
