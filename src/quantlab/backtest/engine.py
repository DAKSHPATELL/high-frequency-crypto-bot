"""Vectorised backtester with an explicit, honest execution model.

Timing, stated once so it is impossible to misread:

    bar t : the strategy observes the close and emits target_weight[t]
    bar t+1 : that weight is the position actually held

``position = target_weight.shift(1)``. This one-bar lag is what stops a
backtest from trading on information it could not have had. It is the single
most common source of results that look brilliant and are not real.

Costs are charged on traded notional, ``|Δposition| × (fee + slippage)``, so a
strategy that flips every bar pays for it -- which is exactly the discipline a
"high frequency" idea needs before it meets a live venue.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from quantlab.backtest.metrics import Metrics, compute_metrics, infer_periods_per_year
from quantlab.errors import InsufficientDataError
from quantlab.strategies.base import Strategy


@dataclass
class BacktestResult:
    """Everything a backtest produced: curves, per-bar frame, and statistics."""

    equity: pd.Series
    returns: pd.Series
    position: pd.Series
    frame: pd.DataFrame
    metrics: Metrics
    strategy: str
    params: dict
    initial_capital: float
    fee_rate: float
    slippage_rate: float

    @property
    def final_equity(self) -> float:
        return float(self.equity.iloc[-1])

    def trades(self) -> pd.DataFrame:
        """Bars where the held position changed, with the cost charged."""
        delta = self.position.diff().fillna(self.position.iloc[0])
        mask = delta.abs() > 1e-12
        return pd.DataFrame(
            {
                "price": self.frame.loc[mask, "close"],
                "from_weight": self.position.shift(1).fillna(0.0)[mask],
                "to_weight": self.position[mask],
                "delta": delta[mask],
                "cost": self.frame.loc[mask, "cost"],
            }
        )

    def summary(self) -> str:
        lines = [
            f"Strategy       {self.strategy}",
            f"Params         {self.params}",
            f"Period         {self.frame.index[0]:%Y-%m-%d %H:%M} -> {self.frame.index[-1]:%Y-%m-%d %H:%M} UTC",
            f"Capital        {self.initial_capital:,.2f} -> {self.final_equity:,.2f}",
            f"Costs          fee {self.fee_rate * 1e4:.1f} bps + slippage {self.slippage_rate * 1e4:.1f} bps per side",
            "",
            self.metrics.format(),
        ]
        return "\n".join(lines)


def run_backtest(
    frame: pd.DataFrame,
    strategy: Strategy,
    initial_capital: float = 10_000.0,
    fee_rate: float = 0.001,
    slippage_rate: float = 0.0005,
    risk_free_rate: float = 0.0,
) -> BacktestResult:
    """Run ``strategy`` over ``frame`` and return curves plus statistics.

    ``fee_rate`` and ``slippage_rate`` are fractions of traded notional charged
    per side (0.001 = 10 bps).
    """
    if len(frame) < 2:
        raise InsufficientDataError(f"Backtest needs at least 2 bars, got {len(frame)}")

    target = strategy(frame)

    work = frame.copy()
    work["target_weight"] = target
    # The lag that makes the result honest -- see the module docstring.
    work["position"] = target.shift(1).fillna(0.0)
    work["bar_return"] = work["close"].pct_change().fillna(0.0)
    work["gross_return"] = work["position"] * work["bar_return"]

    traded = work["position"].diff().fillna(work["position"])
    work["traded_notional"] = traded.abs()
    work["cost"] = work["traded_notional"] * (fee_rate + slippage_rate)
    work["net_return"] = work["gross_return"] - work["cost"]

    # A -100% bar would wipe the account out; clip so the curve stays defined.
    work["equity"] = initial_capital * (1.0 + work["net_return"].clip(lower=-0.999)).cumprod()

    metrics = compute_metrics(
        returns=work["net_return"],
        equity=work["equity"],
        position=work["position"],
        periods_per_year=infer_periods_per_year(pd.DatetimeIndex(work.index)),
        risk_free_rate=risk_free_rate,
    )

    return BacktestResult(
        equity=work["equity"], returns=work["net_return"], position=work["position"],
        frame=work, metrics=metrics, strategy=strategy.name,
        params=dict(strategy.params), initial_capital=initial_capital,
        fee_rate=fee_rate, slippage_rate=slippage_rate,
    )


def buy_and_hold(frame: pd.DataFrame, initial_capital: float = 10_000.0) -> pd.Series:
    """The benchmark every crypto strategy must actually beat."""
    returns = frame["close"].pct_change().fillna(0.0)
    return initial_capital * (1.0 + returns).cumprod()


def compare(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Stack several backtests into one comparison table, best Sharpe first."""
    rows = {name: result.metrics.to_dict() for name, result in results.items()}
    table = pd.DataFrame(rows).T
    return table.sort_values("sharpe", ascending=False) if "sharpe" in table else table
