"""Strategy interface.

A strategy is a pure function from an OHLCV frame to a *target weight* series:

    +1.0  fully long        0.0  flat        -1.0  fully short

Returning a weight rather than buy/sell events lets the same object drive both
the vectorised backtester and the live runner, and makes position sizing a
property of the strategy instead of the execution layer.

The one hard rule: ``generate_signals`` must be causal. The value at bar t may
use data up to and including bar t, never after. The backtester then applies a
one-bar execution lag on top of that.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from quantlab.errors import InsufficientDataError


class Strategy(ABC):
    """Base class for all strategies."""

    #: Bars required before the strategy can emit a non-zero weight.
    warmup: int = 1

    def __init__(self, **params: Any) -> None:
        self.params = params

    @property
    def name(self) -> str:
        return type(self).__name__

    @abstractmethod
    def generate_signals(self, frame: pd.DataFrame) -> pd.Series:
        """Return the target weight for each bar, indexed like ``frame``."""

    def validate(self, frame: pd.DataFrame) -> None:
        if len(frame) <= self.warmup:
            raise InsufficientDataError(
                f"{self.name} needs more than {self.warmup} bars, got {len(frame)}. "
                f"Fetch a longer history (outputsize='full') or use a coarser interval."
            )

    def __call__(self, frame: pd.DataFrame) -> pd.Series:
        self.validate(frame)
        signals = self.generate_signals(frame)
        signals = signals.reindex(frame.index).fillna(0.0).clip(-1.0, 1.0)
        signals.name = "target_weight"
        return signals

    def describe(self) -> dict:
        return {"name": self.name, "warmup": self.warmup, "params": dict(self.params)}

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{self.name}({args})"
