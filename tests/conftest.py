"""Shared fixtures. The whole suite runs offline -- no API key, no network."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlab.cache import DataFrameCache
from quantlab.config import Settings
from quantlab.providers.alphavantage import AlphaVantageProvider
from quantlab.ratelimit import RateLimiter

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeResponse:
    """Stand-in for ``requests.Response``."""

    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload) if isinstance(payload, (dict, list)) else str(payload)

    def json(self):
        if isinstance(self._payload, (dict, list)):
            return self._payload
        raise ValueError("not JSON")


class FakeSession:
    """Records requests and replays a queue of canned responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "timeout": timeout})
        if not self.responses:
            raise AssertionError("FakeSession ran out of queued responses")
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        # Duck-typed rather than isinstance: pytest can import conftest under
        # two module names, which would make isinstance fail on the same class.
        return nxt if hasattr(nxt, "json") else FakeResponse(nxt)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        alphavantage_key="TEST_KEY_NOT_REAL",
        cache_dir=tmp_path / "cache",
        state_dir=tmp_path / "state",
        data_dir=tmp_path / "data",
        max_retries=2,
    )


@pytest.fixture
def limiter(tmp_path):
    """Limiter with generous limits and a no-op sleep, for fast tests."""
    return RateLimiter(
        state_path=tmp_path / "quota.json",
        daily_limit=1000,
        per_minute_limit=1000,
        sleeper=lambda _s: None,
    )


@pytest.fixture
def make_provider(settings, limiter):
    def _make(responses):
        return AlphaVantageProvider(
            settings=settings,
            session=FakeSession(responses),
            limiter=limiter,
            cache=DataFrameCache(settings.cache_dir),
        )

    return _make


@pytest.fixture
def trending_frame() -> pd.DataFrame:
    """400 daily bars with a real uptrend plus noise -- deterministic."""
    rng = np.random.default_rng(42)
    n = 400
    drift = np.linspace(0, 0.85, n)
    noise = np.cumsum(rng.normal(0, 0.012, n))
    close = 30_000 * np.exp(drift + noise)

    index = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    spread = np.abs(rng.normal(0, 0.006, n)) * close
    return pd.DataFrame(
        {
            "open": close * (1 + rng.normal(0, 0.002, n)),
            "high": close + spread,
            "low": close - spread,
            "close": close,
            "volume": rng.uniform(500, 5000, n),
        },
        index=index,
    ).rename_axis("timestamp")


@pytest.fixture
def flat_frame() -> pd.DataFrame:
    """A perfectly flat market: any strategy must lose exactly its costs."""
    index = pd.date_range("2025-01-01", periods=120, freq="D", tz="UTC")
    return pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 10.0},
        index=index,
    ).rename_axis("timestamp")
