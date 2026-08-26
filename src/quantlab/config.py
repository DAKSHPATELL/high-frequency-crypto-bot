"""Environment-driven configuration.

Every knob is settable via an environment variable so the same code runs
unchanged in a notebook, a container, or CI. ``.env`` is loaded if present.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from quantlab.errors import ConfigError


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader.

    Uses python-dotenv when installed, otherwise falls back to a small parser
    so the package has no hard dependency on it. Existing environment
    variables always win over file values.
    """
    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]

        load_dotenv(path, override=False)
        return
    except ImportError:
        pass

    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _project_root() -> Path:
    # src/quantlab/config.py -> src/quantlab -> src -> <root>
    return Path(__file__).resolve().parents[2]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Resolved runtime configuration."""

    alphavantage_key: str | None = None

    # Free tier is 25 requests/day and 5/minute. Override for a premium key.
    av_daily_limit: int = 25
    av_per_minute_limit: int = 5

    av_base_url: str = "https://www.alphavantage.co/query"
    request_timeout: float = 30.0
    max_retries: int = 3

    cache_dir: Path = field(default_factory=lambda: _project_root() / ".cache")
    state_dir: Path = field(default_factory=lambda: _project_root() / ".state")
    data_dir: Path = field(default_factory=lambda: _project_root() / "data")

    # Cache lifetime per bar interval, in seconds. Intraday data goes stale
    # fast; daily data does not. Tuned so a 25/day budget actually lasts.
    cache_ttl_intraday: int = 300
    cache_ttl_daily: int = 6 * 3600

    # Backtest cost model defaults (fractions of notional, per side).
    fee_rate: float = 0.001
    slippage_rate: float = 0.0005

    def require_key(self) -> str:
        """Return the Alpha Vantage key or explain exactly how to set one."""
        if not self.alphavantage_key:
            raise ConfigError(
                "ALPHAVANTAGE_API_KEY is not set.\n"
                "  1. Get a free key: https://www.alphavantage.co/support/#api-key\n"
                "  2. cp .env.example .env\n"
                "  3. Put the key in .env as ALPHAVANTAGE_API_KEY=..."
            )
        return self.alphavantage_key

    def ensure_dirs(self) -> None:
        for directory in (self.cache_dir, self.state_dir, self.data_dir):
            directory.mkdir(parents=True, exist_ok=True)


def load_settings(dotenv_path: Path | None = None) -> Settings:
    """Build ``Settings`` from the environment, loading ``.env`` first."""
    _load_dotenv(dotenv_path or (_project_root() / ".env"))

    root = _project_root()
    return Settings(
        alphavantage_key=os.getenv("ALPHAVANTAGE_API_KEY") or None,
        av_daily_limit=_env_int("AV_DAILY_LIMIT", 25),
        av_per_minute_limit=_env_int("AV_PER_MINUTE_LIMIT", 5),
        av_base_url=os.getenv("AV_BASE_URL", "https://www.alphavantage.co/query"),
        request_timeout=_env_float("QUANTLAB_TIMEOUT", 30.0),
        max_retries=_env_int("QUANTLAB_MAX_RETRIES", 3),
        cache_dir=Path(os.getenv("QUANTLAB_CACHE_DIR", str(root / ".cache"))),
        state_dir=Path(os.getenv("QUANTLAB_STATE_DIR", str(root / ".state"))),
        data_dir=Path(os.getenv("QUANTLAB_DATA_DIR", str(root / "data"))),
        cache_ttl_intraday=_env_int("QUANTLAB_CACHE_TTL_INTRADAY", 300),
        cache_ttl_daily=_env_int("QUANTLAB_CACHE_TTL_DAILY", 6 * 3600),
        fee_rate=_env_float("QUANTLAB_FEE_RATE", 0.001),
        slippage_rate=_env_float("QUANTLAB_SLIPPAGE_RATE", 0.0005),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide cached settings. Call ``get_settings.cache_clear()`` in tests."""
    return load_settings()
