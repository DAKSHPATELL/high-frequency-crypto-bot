"""quantlab - crypto trading algorithm research lab.

Data providers -> indicators -> strategies -> backtest -> paper trading.
"""
__version__ = "0.1.0"

from quantlab.config import Settings, get_settings

__all__ = ["Settings", "get_settings", "__version__"]
