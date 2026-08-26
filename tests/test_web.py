"""The HTTP adapter: routing, coercion, payload shape, and error mapping."""
from __future__ import annotations

import json
import math

import pytest

from quantlab import web
from quantlab.errors import ConfigError, InsufficientDataError, ProviderError, QuotaExhaustedError


class TestQueryParsing:
    def test_reads_parameters(self):
        assert web.parse_query("/api/backtest?symbol=ETH&interval=daily") == {
            "symbol": "ETH", "interval": "daily",
        }

    def test_no_query_is_empty(self):
        assert web.parse_query("/api/catalog") == {}

    def test_last_repeat_wins(self):
        assert web.parse_query("/x?a=1&a=2")["a"] == "2"


class TestParamCoercion:
    def test_types_follow_the_spec(self):
        params = web.coerce_params("ema_cross", {"fast": "8", "slow": "21", "allow_short": "true"})
        assert params == {"fast": 8, "slow": 21, "allow_short": True}

    def test_absent_and_blank_values_are_skipped(self):
        assert web.coerce_params("ema_cross", {"fast": "", "slow": "30"}) == {"slow": 30}

    def test_only_this_strategys_params_are_read(self):
        params = web.coerce_params("ema_cross", {"fast": "8", "entry_window": "50"})
        assert params == {"fast": 8}

    def test_zero_switches_an_optional_filter_off(self):
        """rsi_reversion's trend filter is min=0, and 0 means None, not SMA(0)."""
        assert web.coerce_params("rsi_reversion", {"trend_filter": "0"})["trend_filter"] is None

    def test_zero_on_a_non_optional_param_stays_zero(self):
        assert web.coerce_params("ema_cross", {"fast": "0"})["fast"] == 0

    @pytest.mark.parametrize("raw,expected", [("true", True), ("1", True), ("on", True),
                                              ("false", False), ("0", False), ("no", False)])
    def test_boolean_spellings(self, raw, expected):
        assert web.coerce_params("ema_cross", {"allow_short": raw})["allow_short"] is expected


class TestCatalog:
    def test_lists_providers_intervals_and_strategies(self):
        data = web.catalog()
        assert {p["id"] for p in data["providers"]} == {"kraken", "alphavantage", "sample"}
        assert "daily" in data["intervals"]
        assert {s["id"] for s in data["strategies"]} == set(web.REGISTRY)

    def test_every_strategy_carries_its_param_spec(self):
        for entry in web.catalog()["strategies"]:
            assert entry["params"], f"{entry['id']} has no UI params"
            for spec in entry["params"]:
                assert {"name", "label", "type", "default"} <= set(spec)

    def test_param_spec_names_are_real_constructor_arguments(self):
        """A typo here would surface as a 400 only when a user moved the slider."""
        import inspect

        for name, cls in web.REGISTRY.items():
            accepted = set(inspect.signature(cls.__init__).parameters)
            for spec in web.PARAM_SPEC[name]:
                assert spec["name"] in accepted, f"{name}.{spec['name']} is not a constructor arg"

    def test_alphavantage_is_unavailable_without_a_key(self, monkeypatch):
        monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
        av = next(p for p in web.catalog()["providers"] if p["id"] == "alphavantage")
        assert av["available"] is False


class TestBacktestPayload:
    @pytest.fixture
    def payload(self):
        return web.backtest_payload(provider_id="sample", symbol="BTC", interval="daily")

    def test_carries_every_block_the_ui_reads(self, payload):
        assert {"meta", "strategy", "costs", "metrics", "benchmark", "series", "trades"} <= set(payload)

    def test_every_series_shares_one_length(self, payload):
        lengths = {k: len(v) for k, v in payload["series"].items()}
        assert len(set(lengths.values())) == 1, lengths

    def test_edge_is_return_minus_hold(self, payload):
        expected = payload["metrics"]["total_return"] - payload["benchmark"]["hold_return"]
        assert payload["benchmark"]["edge"] == pytest.approx(expected)

    def test_is_json_serialisable(self, payload):
        """NaN would serialise as bare `NaN`, which JSON.parse rejects."""
        text = json.dumps(payload, default=str)
        assert "NaN" not in text and "Infinity" not in text

    def test_downsampling_does_not_change_the_statistics(self):
        """Metrics come off the full series; only the plot is thinned."""
        dense = web.backtest_payload(provider_id="sample", interval="daily", max_points=100)
        full = web.backtest_payload(provider_id="sample", interval="daily", max_points=100_000)
        assert dense["metrics"]["sharpe"] == pytest.approx(full["metrics"]["sharpe"])
        assert dense["metrics"]["total_return"] == pytest.approx(full["metrics"]["total_return"])
        assert len(dense["series"]["equity"]) < len(full["series"]["equity"])

    def test_params_reach_the_strategy(self):
        payload = web.backtest_payload(
            provider_id="sample", strategy_name="ema_cross", params={"fast": 5, "slow": 40}
        )
        assert payload["strategy"]["params"]["fast"] == 5
        assert payload["strategy"]["params"]["slow"] == 40


class TestCleaning:
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_floats_become_null(self, value):
        assert web._clean(value) is None

    def test_finite_floats_pass_through(self):
        assert web._clean(1.5) == 1.5

    def test_numpy_scalars_are_unwrapped(self):
        import numpy as np

        assert web._clean(np.float64(2.5)) == 2.5
        assert not isinstance(web._clean(np.int64(3)), np.integer)


class TestErrorMapping:
    @pytest.mark.parametrize(
        "exc,status",
        [
            (ConfigError("no key"), 400),
            (ValueError("bad"), 400),
            (QuotaExhaustedError("spent"), 429),
            (InsufficientDataError("too short"), 422),
            (ProviderError("upstream down"), 502),
            (RuntimeError("boom"), 500),
        ],
    )
    def test_status_per_failure_mode(self, exc, status):
        assert web.error_payload(exc)[0] == status

    def test_body_names_the_exception(self):
        _, body = web.error_payload(ProviderError("upstream down"))
        assert body["error"] == "ProviderError"
        assert "upstream down" in body["message"]

    def test_quota_is_checked_before_the_generic_rate_limit(self):
        """QuotaExhaustedError subclasses RateLimitError; both map to 429."""
        assert web.error_payload(QuotaExhaustedError("x"))[1]["error"] == "QuotaExhaustedError"


class TestDispatch:
    def test_catalog_route(self):
        status, body = web.dispatch("catalog", "/api/catalog")
        assert status == 200 and "strategies" in body

    def test_backtest_route(self):
        status, body = web.dispatch("backtest", "/api/backtest?provider=sample&strategy=ema_cross")
        assert status == 200
        assert body["strategy"]["id"] == "ema_cross"

    def test_bars_route(self):
        status, body = web.dispatch("bars", "/api/bars?provider=sample&limit=50")
        assert status == 200 and len(body["bars"]) == 50

    def test_quote_route(self):
        status, body = web.dispatch("quote", "/api/quote?provider=sample")
        assert status == 200 and body["price"] > 0

    def test_unknown_route_is_404(self):
        assert web.dispatch("nope", "/api/nope")[0] == 404

    def test_unknown_strategy_is_400_not_a_crash(self):
        status, body = web.dispatch("backtest", "/api/backtest?provider=sample&strategy=moon")
        assert status == 400 and "Unknown strategy" in body["message"]

    def test_unknown_provider_is_400(self):
        status, body = web.dispatch("backtest", "/api/backtest?provider=nasdaq")
        assert status == 400

    def test_never_raises(self):
        """Every route must return JSON; an exception would be an HTML 500."""
        for name in list(web.ROUTES) + ["bogus"]:
            status, body = web.dispatch(name, f"/api/{name}?provider=sample&symbol=&interval=zzz")
            assert isinstance(status, int) and isinstance(body, dict)


def test_api_handlers_import_and_expose_a_handler():
    """Vercel's Python runtime looks for a module-level `handler` class."""
    import importlib.util
    from pathlib import Path

    api_dir = Path(__file__).resolve().parents[1] / "api"
    files = sorted(api_dir.glob("*.py"))
    assert {f.stem for f in files} == set(web.ROUTES)

    for path in files:
        spec = importlib.util.spec_from_file_location(f"api_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert hasattr(module, "handler"), f"{path.name} has no `handler`"


def test_serverless_bootstrap_writes_only_to_tmp(monkeypatch):
    """Vercel's filesystem is read-only outside /tmp."""
    for key in ("QUANTLAB_CACHE_DIR", "QUANTLAB_STATE_DIR", "QUANTLAB_DATA_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("VERCEL", "1")

    settings = web.bootstrap()
    for directory in (settings.cache_dir, settings.state_dir, settings.data_dir):
        assert str(directory).startswith("/tmp/"), directory


def test_serialize_bars_shape():
    provider = web.get_provider("sample")
    rows = web.serialize_bars(provider.fetch_ohlcv("BTC", "USD", "daily", limit=10), limit=4)
    assert len(rows) == 4
    assert set(rows[0]) == {"t", "o", "h", "l", "c", "v"}
    assert all(math.isfinite(row["c"]) for row in rows)
