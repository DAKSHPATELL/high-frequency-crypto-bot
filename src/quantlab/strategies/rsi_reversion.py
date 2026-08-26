"""Mean reversion: RSI oversold/overbought with a neutral exit band."""
from __future__ import annotations

import pandas as pd

from quantlab.indicators import rsi, sma
from quantlab.strategies.base import Strategy


class RsiReversionStrategy(Strategy):
    """Buy oversold, exit on the return to neutral.

    State is carried forward deliberately: entering at RSI < 30 and holding
    until RSI > 50 is a different (and far more tradeable) system than being
    long only on the bars where RSI happens to sit below 30.

    ``trend_filter`` optionally suppresses longs below a long SMA -- crypto
    downtrends are where naive dip-buying does most of its damage.
    """

    def __init__(
        self,
        period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0,
        exit_level: float = 50.0,
        allow_short: bool = False,
        trend_filter: int | None = 200,
    ) -> None:
        super().__init__(
            period=period, oversold=oversold, overbought=overbought,
            exit_level=exit_level, allow_short=allow_short, trend_filter=trend_filter,
        )
        self.period, self.oversold, self.overbought = period, oversold, overbought
        self.exit_level, self.allow_short, self.trend_filter = exit_level, allow_short, trend_filter
        self.warmup = max(period, trend_filter or 0)

    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        close = frame["close"]
        rsi_values = rsi(close, self.period)

        uptrend = (
            close > sma(close, self.trend_filter)
            if self.trend_filter
            else pd.Series(True, index=frame.index)
        )

        weights = []
        position = 0.0
        for level, in_uptrend in zip(rsi_values.to_numpy(), uptrend.fillna(False).to_numpy(), strict=True):
            if pd.isna(level):
                weights.append(0.0)
                continue
            if position == 0.0:
                if level < self.oversold and in_uptrend:
                    position = 1.0
                elif self.allow_short and level > self.overbought and not in_uptrend:
                    position = -1.0
            elif position > 0.0 and level >= self.exit_level:
                position = 0.0
            elif position < 0.0 and level <= self.exit_level:
                position = 0.0
            weights.append(position)

        return pd.Series(weights, index=frame.index, dtype=float)
