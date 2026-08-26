"""Built-in strategies and the registry the CLI resolves names against."""
from quantlab.strategies.base import Strategy
from quantlab.strategies.donchian_breakout import DonchianBreakoutStrategy
from quantlab.strategies.ema_cross import EmaCrossStrategy
from quantlab.strategies.rsi_reversion import RsiReversionStrategy

REGISTRY: dict[str, type[Strategy]] = {
    "ema_cross": EmaCrossStrategy,
    "rsi_reversion": RsiReversionStrategy,
    "donchian_breakout": DonchianBreakoutStrategy,
}

__all__ = [
    "Strategy", "EmaCrossStrategy", "RsiReversionStrategy",
    "DonchianBreakoutStrategy", "REGISTRY", "build_strategy",
]


def build_strategy(name: str, **params) -> Strategy:
    """Instantiate a registered strategy by name."""
    try:
        return REGISTRY[name](**params)
    except KeyError:
        raise ValueError(
            f"Unknown strategy {name!r}. Available: {', '.join(sorted(REGISTRY))}"
        ) from None
