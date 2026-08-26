"""Breakout: Donchian channel with a separate, faster exit channel."""
from __future__ import annotations

import pandas as pd

from quantlab.indicators import donchian
from quantlab.strategies.base import Strategy


class DonchianBreakoutStrategy(Strategy):
    """Enter on an N-bar breakout, exit on a shorter M-bar reversal.

    The asymmetric windows are the point: a slow entry filters noise while a
    fast exit gives back less of an unwound move. Channel levels come from
    ``indicators.donchian``, which is shifted one bar so the breakout is tested
    against the *prior* range rather than a range that includes the breakout.
    """

    def __init__(self, entry_window: int = 20, exit_window: int = 10, allow_short: bool = False) -> None:
        if exit_window > entry_window:
            raise ValueError(
                f"exit_window ({exit_window}) should not exceed entry_window ({entry_window})"
            )
        super().__init__(entry_window=entry_window, exit_window=exit_window, allow_short=allow_short)
        self.entry_window, self.exit_window, self.allow_short = entry_window, exit_window, allow_short
        self.warmup = entry_window + 1

    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        high, low, close = frame["high"], frame["low"], frame["close"]
        entry = donchian(high, low, self.entry_window)
        exit_ch = donchian(high, low, self.exit_window)

        weights = []
        position = 0.0
        rows = zip(
            close.to_numpy(), entry["upper"].to_numpy(), entry["lower"].to_numpy(),
            exit_ch["upper"].to_numpy(), exit_ch["lower"].to_numpy(),
            strict=True,
        )
        for price, up_in, low_in, up_out, low_out in rows:
            if pd.isna(up_in) or pd.isna(low_in):
                weights.append(0.0)
                continue
            if position == 0.0:
                if price > up_in:
                    position = 1.0
                elif self.allow_short and price < low_in:
                    position = -1.0
            elif position > 0.0 and not pd.isna(low_out) and price < low_out:
                position = 0.0
            elif position < 0.0 and not pd.isna(up_out) and price > up_out:
                position = 0.0
            weights.append(position)

        return pd.Series(weights, index=frame.index, dtype=float)
