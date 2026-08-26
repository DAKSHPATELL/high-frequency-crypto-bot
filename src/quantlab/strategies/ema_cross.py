"""Trend following: fast/slow EMA crossover."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.indicators import atr, ema
from quantlab.strategies.base import Strategy


class EmaCrossStrategy(Strategy):
    """Long when the fast EMA is above the slow EMA.

    ``allow_short`` flips the downside to -1 instead of flat. ``vol_target``,
    when set, scales the weight so each position carries roughly the same ATR
    risk -- which keeps a quiet regime from being under-allocated and a violent
    one from dominating the P&L.
    """

    def __init__(
        self,
        fast: int = 12,
        slow: int = 26,
        allow_short: bool = False,
        vol_target: float | None = None,
        atr_period: int = 14,
    ) -> None:
        if fast >= slow:
            raise ValueError(f"fast ({fast}) must be shorter than slow ({slow})")
        super().__init__(
            fast=fast, slow=slow, allow_short=allow_short,
            vol_target=vol_target, atr_period=atr_period,
        )
        self.fast, self.slow = fast, slow
        self.allow_short, self.vol_target, self.atr_period = allow_short, vol_target, atr_period
        self.warmup = max(slow, atr_period if vol_target else 0)

    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        close = frame["close"]
        fast_line, slow_line = ema(close, self.fast), ema(close, self.slow)

        raw = np.where(fast_line > slow_line, 1.0, -1.0 if self.allow_short else 0.0)
        weight = pd.Series(raw, index=frame.index, dtype=float)
        weight[fast_line.isna() | slow_line.isna()] = 0.0

        if self.vol_target is not None:
            atr_pct = atr(frame["high"], frame["low"], close, self.atr_period) / close
            scale = (self.vol_target / atr_pct.replace(0.0, np.nan)).clip(upper=1.0)
            weight = (weight * scale.fillna(0.0)).clip(-1.0, 1.0)

        return weight
