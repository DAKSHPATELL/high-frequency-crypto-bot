"""Backtester semantics: execution lag, cost accounting, and metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.backtest import buy_and_hold, compare, run_backtest
from quantlab.backtest.metrics import compute_metrics, infer_periods_per_year, max_drawdown
from quantlab.errors import InsufficientDataError
from quantlab.strategies import build_strategy
from quantlab.strategies.base import Strategy


class AlwaysLong(Strategy):
    warmup = 1

    def generate_signals(self, frame):
        return pd.Series(1.0, index=frame.index)


class SameBarMomentum(Strategy):
    """Long whenever the *current* bar closed up.

    Only profitable if you could execute at the very close you just observed.
    The engine's one-bar lag is what takes that impossible edge away.
    """

    warmup = 1

    def generate_signals(self, frame):
        returns = frame["close"].pct_change().fillna(0.0)
        return pd.Series(np.where(returns > 0, 1.0, 0.0), index=frame.index)


class TestExecutionLag:
    def test_position_is_exactly_the_shifted_target(self, trending_frame):
        """The whole honesty guarantee, asserted directly."""
        strategy = build_strategy("ema_cross")
        result = run_backtest(trending_frame, strategy, fee_rate=0, slippage_rate=0)
        expected = strategy(trending_frame).shift(1).fillna(0.0)
        pd.testing.assert_series_equal(
            result.position, expected, check_names=False
        )

    def test_first_bar_is_always_flat(self, trending_frame):
        result = run_backtest(trending_frame, AlwaysLong(), fee_rate=0, slippage_rate=0)
        assert result.position.iloc[0] == 0.0
        assert result.position.iloc[1] == 1.0

    def test_lag_strips_the_same_bar_edge(self, trending_frame):
        """Same-bar execution would harvest every up-bar; the lag must not."""
        signals = SameBarMomentum()(trending_frame)
        bar_returns = trending_frame["close"].pct_change().fillna(0.0)

        same_bar_pnl = float((signals * bar_returns).sum())   # impossible fill
        lagged_pnl = float(
            run_backtest(trending_frame, SameBarMomentum(), fee_rate=0, slippage_rate=0).returns.sum()
        )

        assert same_bar_pnl > 0, "fixture should contain up-bars"
        assert lagged_pnl < same_bar_pnl / 2, (
            f"lagged P&L {lagged_pnl:.4f} is too close to the impossible "
            f"same-bar P&L {same_bar_pnl:.4f} -- execution lag may not be applied"
        )


class TestCostAccounting:
    def test_flat_market_loses_exactly_the_round_trip_cost(self, flat_frame):
        """One entry in a market that never moves = one side of cost."""
        result = run_backtest(
            flat_frame, AlwaysLong(), initial_capital=10_000,
            fee_rate=0.001, slippage_rate=0.0005,
        )
        expected = 10_000 * (1 - 0.0015)
        assert result.final_equity == pytest.approx(expected, rel=1e-9)

    def test_zero_cost_matches_buy_and_hold(self, trending_frame):
        """Always-long with no costs is buy-and-hold: the bar-0 signal is
        filled into bar 1, so the first bar's return is captured."""
        result = run_backtest(trending_frame, AlwaysLong(), fee_rate=0, slippage_rate=0)
        hold = buy_and_hold(trending_frame, 10_000)
        assert result.final_equity == pytest.approx(float(hold.iloc[-1]), rel=1e-9)

    def test_higher_fees_never_help(self, trending_frame):
        cheap = run_backtest(trending_frame, build_strategy("ema_cross"), fee_rate=0.0001, slippage_rate=0)
        pricey = run_backtest(trending_frame, build_strategy("ema_cross"), fee_rate=0.01, slippage_rate=0)
        assert pricey.final_equity < cheap.final_equity

    def test_costs_are_only_charged_on_position_changes(self, trending_frame):
        result = run_backtest(trending_frame, AlwaysLong(), fee_rate=0.001, slippage_rate=0.0)
        assert (result.frame["cost"] > 0).sum() == 1


class TestMetrics:
    def test_max_drawdown_on_a_known_curve(self):
        equity = pd.Series([100.0, 120.0, 60.0, 90.0])
        value, _ = max_drawdown(equity)
        assert value == pytest.approx(-0.5)

    def test_no_drawdown_on_a_rising_curve(self):
        assert max_drawdown(pd.Series([1.0, 2.0, 3.0]))[0] == pytest.approx(0.0)

    def test_periods_per_year_from_daily_bars(self):
        index = pd.date_range("2025-01-01", periods=100, freq="D", tz="UTC")
        assert infer_periods_per_year(index) == pytest.approx(365.0)

    def test_periods_per_year_from_minute_bars(self):
        index = pd.date_range("2025-01-01", periods=100, freq="1min", tz="UTC")
        assert infer_periods_per_year(index) == pytest.approx(525_600.0)

    def test_empty_returns_give_zeroed_metrics(self):
        empty = pd.Series(dtype=float)
        metrics = compute_metrics(empty, empty, empty)
        assert metrics.n_bars == 0
        assert metrics.sharpe == 0.0

    def test_sharpe_is_zero_when_returns_never_vary(self, flat_frame):
        result = run_backtest(flat_frame, AlwaysLong(), fee_rate=0, slippage_rate=0)
        assert result.metrics.sharpe == 0.0

    def test_exposure_is_full_for_an_always_long_strategy(self, trending_frame):
        result = run_backtest(trending_frame, AlwaysLong(), fee_rate=0, slippage_rate=0)
        assert result.metrics.exposure == pytest.approx(1 - 1 / len(trending_frame), abs=1e-3)


class TestResultObject:
    def test_trades_table_lists_each_position_change(self, trending_frame):
        result = run_backtest(trending_frame, build_strategy("ema_cross"))
        trades = result.trades()
        assert len(trades) == result.metrics.n_trades
        assert {"price", "from_weight", "to_weight", "delta", "cost"} <= set(trades.columns)

    def test_summary_mentions_the_strategy(self, trending_frame):
        result = run_backtest(trending_frame, build_strategy("ema_cross"))
        assert "EmaCross" in result.summary()

    def test_compare_ranks_by_sharpe(self, trending_frame):
        results = {
            name: run_backtest(trending_frame, build_strategy(name))
            for name in ("ema_cross", "donchian_breakout")
        }
        table = compare(results)
        assert list(table.index) == sorted(
            table.index, key=lambda n: results[n].metrics.sharpe, reverse=True
        )


def test_rejects_a_single_bar():
    one = pd.DataFrame(
        {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]},
        index=pd.date_range("2025-01-01", periods=1, tz="UTC"),
    )
    with pytest.raises(InsufficientDataError):
        run_backtest(one, AlwaysLong())
