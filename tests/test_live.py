"""Paper broker accounting and the quota-aware live loop."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from quantlab.errors import QuotaExhaustedError
from quantlab.live import LiveRunner, PaperBroker, check_budget
from quantlab.strategies import build_strategy


class TestPaperBroker:
    def test_starts_flat(self):
        broker = PaperBroker(initial_capital=10_000)
        assert broker.equity(100.0) == 10_000
        assert broker.weight(100.0) == 0.0

    def test_full_allocation_costs_fees(self):
        broker = PaperBroker(initial_capital=10_000, fee_rate=0.001, slippage_rate=0.0)
        fill = broker.rebalance(1.0, 100.0)
        assert fill is not None and fill.side == "buy"
        assert broker.equity(100.0) == pytest.approx(10_000 * (1 - 0.001), rel=1e-9)

    def test_slippage_worsens_the_buy_price(self):
        broker = PaperBroker(fee_rate=0.0, slippage_rate=0.01)
        fill = broker.rebalance(1.0, 100.0)
        assert fill.price == pytest.approx(101.0)

    def test_slippage_worsens_the_sell_price(self):
        broker = PaperBroker(fee_rate=0.0, slippage_rate=0.01)
        broker.rebalance(1.0, 100.0)
        fill = broker.rebalance(0.0, 100.0)
        assert fill.price == pytest.approx(99.0)

    def test_profit_is_marked_to_market(self):
        broker = PaperBroker(initial_capital=10_000, fee_rate=0.0, slippage_rate=0.0)
        broker.rebalance(1.0, 100.0)
        assert broker.equity(110.0) == pytest.approx(11_000)
        assert broker.unrealized_pnl(110.0) == pytest.approx(1_000)

    def test_dust_rebalances_are_skipped(self):
        broker = PaperBroker(initial_capital=10_000, fee_rate=0.0, slippage_rate=0.0)
        broker.rebalance(1.0, 100.0)
        assert broker.rebalance(1.00001, 100.0) is None
        assert len(broker.fills) == 1

    def test_shorting_is_off_unless_enabled(self):
        broker = PaperBroker(allow_short=False)
        broker.rebalance(-1.0, 100.0)
        assert broker.quantity == pytest.approx(0.0)

    def test_shorting_works_when_enabled(self):
        broker = PaperBroker(allow_short=True, fee_rate=0.0, slippage_rate=0.0)
        broker.rebalance(-1.0, 100.0)
        assert broker.quantity < 0

    def test_rejects_a_non_positive_price(self):
        with pytest.raises(ValueError, match="price must be positive"):
            PaperBroker().rebalance(1.0, 0.0)

    def test_fills_persist_as_jsonl(self, tmp_path):
        broker = PaperBroker()
        broker.rebalance(1.0, 100.0, datetime.now(timezone.utc))
        path = tmp_path / "fills.jsonl"
        broker.save_fills(path)
        assert len(path.read_text().strip().splitlines()) == 1


class TestBudgetCheck:
    def test_one_minute_polling_does_not_fit_25_a_day(self):
        check = check_budget(poll_seconds=60, daily_limit=25)
        assert not check.sustainable
        assert check.min_interval_seconds == pytest.approx(3456.0)
        assert "ccxt" in check.message

    def test_hourly_polling_fits(self):
        assert check_budget(poll_seconds=3600, daily_limit=25).sustainable

    def test_uncapped_provider_always_fits(self):
        assert check_budget(poll_seconds=1, daily_limit=None).sustainable


class FakeProvider:
    """Replays frames; optionally raises once the queue is empty."""

    name = "fake"

    def __init__(self, frame, fail_after=None):
        self.frame = frame
        self.fail_after = fail_after
        self.calls = 0

    def fetch_ohlcv(self, **kwargs):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise QuotaExhaustedError("budget spent")
        return self.frame


class TestLiveRunner:
    def _runner(self, frame, **kwargs):
        return LiveRunner(
            provider=FakeProvider(frame, **kwargs),
            strategy=build_strategy("ema_cross", fast=5, slow=15),
            broker=PaperBroker(initial_capital=10_000),
            poll_seconds=0, max_ticks=3,
        )

    def test_tick_returns_a_full_record(self, trending_frame):
        record = self._runner(trending_frame).tick()
        for key in ("timestamp", "price", "target_weight", "equity", "bars"):
            assert key in record
        assert record["bars"] == len(trending_frame)

    def test_run_stops_at_max_ticks(self, trending_frame):
        runner = self._runner(trending_frame)
        runner.run()
        assert runner.ticks == 3

    def test_run_stops_when_the_quota_is_spent(self, trending_frame):
        runner = self._runner(trending_frame, fail_after=1)
        runner.run()
        assert runner.ticks == 1

    def test_ticks_are_logged_as_jsonl(self, trending_frame, tmp_path):
        runner = self._runner(trending_frame)
        runner.log_path = tmp_path / "ticks.jsonl"
        runner.run()
        assert len(runner.log_path.read_text().strip().splitlines()) == 3

    def test_report_is_a_frame(self, trending_frame):
        runner = self._runner(trending_frame)
        runner.run()
        assert isinstance(runner.report(), pd.DataFrame)
