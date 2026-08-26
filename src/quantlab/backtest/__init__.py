"""Backtesting engine and performance metrics."""
from quantlab.backtest.engine import BacktestResult, buy_and_hold, compare, run_backtest
from quantlab.backtest.metrics import Metrics, compute_metrics, infer_periods_per_year, max_drawdown

__all__ = [
    "run_backtest", "BacktestResult", "buy_and_hold", "compare",
    "Metrics", "compute_metrics", "max_drawdown", "infer_periods_per_year",
]
