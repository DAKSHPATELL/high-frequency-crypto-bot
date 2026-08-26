"""Technical indicators, implemented directly on pandas.

Written out rather than pulled from a library so the maths is auditable and
the package has no indicator dependency to break. Every function is
*causal*: the value at bar t uses only data up to and including bar t. That
property is what keeps the backtester honest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average (pandas ``adjust=False`` recursion)."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI, in 0-100.

    Wilder smoothing is an EMA with alpha = 1/period, which is why this uses
    ``ewm(alpha=...)`` rather than a rolling mean.
    """
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # A window with no losses is maximally overbought, not undefined.
    return out.where(avg_loss != 0.0, 100.0).where(avg_gain.notna())


def macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """MACD line, signal line and histogram."""
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "histogram": macd_line - signal_line}
    )


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average true range, Wilder-smoothed. The volatility unit for sizing."""
    return true_range(high, low, close).ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()


def bollinger(series: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    middle = sma(series, window)
    spread = series.rolling(window=window, min_periods=window).std(ddof=0) * num_std
    return pd.DataFrame(
        {"middle": middle, "upper": middle + spread, "lower": middle - spread}
    )


def donchian(high: pd.Series, low: pd.Series, window: int = 20) -> pd.DataFrame:
    """Donchian channel from the *prior* ``window`` bars.

    Shifted by one bar so the current bar's own high cannot define the level it
    is being tested against -- the classic look-ahead bug in breakout systems.
    """
    upper = high.rolling(window=window, min_periods=window).max().shift(1)
    lower = low.rolling(window=window, min_periods=window).min().shift(1)
    return pd.DataFrame({"upper": upper, "lower": lower, "middle": (upper + lower) / 2.0})


def zscore(series: pd.Series, window: int = 20) -> pd.Series:
    """Rolling standardisation, for mean-reversion signals."""
    rolling = series.rolling(window=window, min_periods=window)
    std = rolling.std(ddof=0)
    return (series - rolling.mean()) / std.replace(0.0, np.nan)


def realized_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    """Rolling standard deviation of log returns (per bar, not annualised)."""
    return np.log(close / close.shift(1)).rolling(window=window, min_periods=window).std(ddof=0)


def add_default_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach a standard indicator set to an OHLCV frame."""
    out = frame.copy()
    close, high, low = out["close"], out["high"], out["low"]

    out["ema_fast"] = ema(close, 12)
    out["ema_slow"] = ema(close, 26)
    out["rsi_14"] = rsi(close, 14)
    out[["macd", "macd_signal", "macd_hist"]] = macd(close).values
    out["atr_14"] = atr(high, low, close, 14)
    out["vol_20"] = realized_volatility(close, 20)
    return out
