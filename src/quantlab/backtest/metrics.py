"""Performance statistics for a strategy equity curve."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

# Bars per year, keyed by median bar spacing in seconds. Crypto trades every
# day, so the year is 365 days -- not the 252 trading days used for equities.
SECONDS_PER_YEAR = 365 * 24 * 3600


def infer_periods_per_year(index: pd.DatetimeIndex) -> float:
    """Estimate bars-per-year from the median gap between timestamps."""
    if len(index) < 3:
        return 365.0
    gaps = pd.Series(index).diff().dt.total_seconds().dropna()
    median = float(gaps.median())
    if not np.isfinite(median) or median <= 0:
        return 365.0
    return SECONDS_PER_YEAR / median


def max_drawdown(equity: pd.Series) -> tuple[float, pd.Timestamp | None]:
    """Worst peak-to-trough decline as a negative fraction, and when it bottomed."""
    if equity.empty:
        return 0.0, None
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min()), drawdown.idxmin()


@dataclass
class Metrics:
    """Summary statistics. All rates are fractions, not percentages."""

    total_return: float
    cagr: float
    ann_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    win_rate: float
    profit_factor: float
    exposure: float
    n_trades: int
    turnover: float
    n_bars: int

    def to_dict(self) -> dict:
        return asdict(self)

    def format(self) -> str:
        pct = lambda x: f"{x * 100:>8.2f}%"  # noqa: E731
        return "\n".join(
            [
                f"  Total return   {pct(self.total_return)}",
                f"  CAGR           {pct(self.cagr)}",
                f"  Ann. vol       {pct(self.ann_volatility)}",
                f"  Sharpe         {self.sharpe:>9.2f}",
                f"  Sortino        {self.sortino:>9.2f}",
                f"  Max drawdown   {pct(self.max_drawdown)}",
                f"  Calmar         {self.calmar:>9.2f}",
                f"  Win rate       {pct(self.win_rate)}",
                f"  Profit factor  {self.profit_factor:>9.2f}",
                f"  Exposure       {pct(self.exposure)}",
                f"  Trades         {self.n_trades:>9d}",
                f"  Turnover       {self.turnover:>9.2f}x",
                f"  Bars           {self.n_bars:>9d}",
            ]
        )


def compute_metrics(
    returns: pd.Series,
    equity: pd.Series,
    position: pd.Series,
    periods_per_year: float | None = None,
    risk_free_rate: float = 0.0,
) -> Metrics:
    """Build a ``Metrics`` record from per-bar net returns and the equity curve.

    ``returns`` are net-of-cost simple returns per bar. ``risk_free_rate`` is
    annualised and de-annualised internally before the excess-return maths.
    """
    returns = returns.dropna()
    n_bars = len(returns)
    if n_bars == 0:
        return Metrics(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    ppy = periods_per_year or infer_periods_per_year(pd.DatetimeIndex(returns.index))
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)

    years = n_bars / ppy
    growth = float(equity.iloc[-1] / equity.iloc[0])
    cagr = (growth ** (1 / years) - 1.0) if years > 0 and growth > 0 else 0.0

    per_bar_rf = risk_free_rate / ppy
    excess = returns - per_bar_rf

    std = float(returns.std(ddof=1))
    ann_vol = std * np.sqrt(ppy) if np.isfinite(std) else 0.0
    sharpe = float(excess.mean() / std * np.sqrt(ppy)) if std > 0 else 0.0

    downside = excess[excess < 0]
    downside_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    sortino = float(excess.mean() / downside_std * np.sqrt(ppy)) if downside_std > 0 else 0.0

    mdd, _ = max_drawdown(equity)
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0

    active = returns[position.reindex(returns.index).fillna(0.0) != 0.0]
    win_rate = float((active > 0).mean()) if len(active) else 0.0

    gains = float(returns[returns > 0].sum())
    losses = float(-returns[returns < 0].sum())
    profit_factor = gains / losses if losses > 0 else (float("inf") if gains > 0 else 0.0)

    pos = position.reindex(returns.index).fillna(0.0)
    exposure = float((pos != 0.0).mean())
    trade_deltas = pos.diff().fillna(pos.iloc[0] if len(pos) else 0.0)
    n_trades = int((trade_deltas.abs() > 1e-12).sum())
    turnover = float(trade_deltas.abs().sum())

    return Metrics(
        total_return=total_return, cagr=cagr, ann_volatility=ann_vol,
        sharpe=sharpe, sortino=sortino, max_drawdown=mdd, calmar=calmar,
        win_rate=win_rate, profit_factor=profit_factor, exposure=exposure,
        n_trades=n_trades, turnover=turnover, n_bars=n_bars,
    )
