"""HTTP adapter: turns quantlab objects into JSON the browser UI can render.

Kept inside the package (rather than beside the serverless handlers) so the
payload-shaping logic is unit-tested with everything else, and so each
`api/*.py` function stays a thin transport shim.

Serverless note: Vercel's filesystem is read-only except /tmp, and that /tmp is
per-instance and short-lived. `bootstrap()` therefore redirects the cache and
quota-state directories there. The consequence is honest and worth stating: on
serverless the daily-quota counter is best-effort per instance, not a global
guarantee. Alpha Vantage's own limit is the real backstop.
"""
from __future__ import annotations

import math
import os
from typing import Any

import pandas as pd

from quantlab.backtest import buy_and_hold, run_backtest
from quantlab.config import Settings, load_settings
from quantlab.errors import (
    ConfigError,
    InsufficientDataError,
    ProviderError,
    QuantlabError,
    QuotaExhaustedError,
    RateLimitError,
)
from quantlab.indicators import add_default_indicators
from quantlab.providers import get_provider
from quantlab.strategies import REGISTRY, build_strategy

# Providers the web app offers. CCXT is intentionally absent: it adds ~80MB to
# every function bundle for what `KrakenProvider` does with `requests` alone.
# It remains available from the CLI and the Python API for local work.
#
# Kraken is the live default because it needs no key, has no daily cap, and
# does not block US datacentre IPs -- which is where these functions run, and
# why Binance cannot be used here.
PROVIDERS = {
    "kraken": {"label": "Kraken (live, no key)", "needs_key": False, "daily_limit": None},
    "alphavantage": {"label": "Alpha Vantage", "needs_key": True, "daily_limit": 25},
    "sample": {"label": "Sample data (synthetic)", "needs_key": False, "daily_limit": None, "synthetic": True},
}

INTERVALS = ["1min", "5min", "15min", "30min", "60min", "daily", "weekly", "monthly"]

# UI-editable parameters per strategy. This is presentation metadata, so it
# lives with the web adapter rather than inside the strategy classes.
PARAM_SPEC: dict[str, list[dict[str, Any]]] = {
    "ema_cross": [
        {"name": "fast", "label": "Fast EMA", "type": "int", "default": 12, "min": 2, "max": 200},
        {"name": "slow", "label": "Slow EMA", "type": "int", "default": 26, "min": 3, "max": 400},
        {"name": "allow_short", "label": "Allow short", "type": "bool", "default": False},
    ],
    "rsi_reversion": [
        {"name": "period", "label": "RSI period", "type": "int", "default": 14, "min": 2, "max": 100},
        {"name": "oversold", "label": "Oversold", "type": "float", "default": 30.0, "min": 1, "max": 50},
        {"name": "exit_level", "label": "Exit level", "type": "float", "default": 50.0, "min": 10, "max": 90},
        {"name": "trend_filter", "label": "Trend SMA (0 = off)", "type": "int", "default": 200, "min": 0, "max": 400},
    ],
    "donchian_breakout": [
        {"name": "entry_window", "label": "Entry window", "type": "int", "default": 20, "min": 2, "max": 200},
        {"name": "exit_window", "label": "Exit window", "type": "int", "default": 10, "min": 2, "max": 200},
        {"name": "allow_short", "label": "Allow short", "type": "bool", "default": False},
    ],
}


def bootstrap() -> Settings:
    """Load settings, redirecting writable paths to /tmp on serverless."""
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        os.environ.setdefault("QUANTLAB_CACHE_DIR", "/tmp/quantlab-cache")
        os.environ.setdefault("QUANTLAB_STATE_DIR", "/tmp/quantlab-state")
        os.environ.setdefault("QUANTLAB_DATA_DIR", "/tmp/quantlab-data")
        # /tmp survives between warm invocations, so a longer TTL genuinely
        # protects the daily budget instead of just deferring the spend.
        os.environ.setdefault("QUANTLAB_CACHE_TTL_INTRADAY", "900")
    settings = load_settings()
    settings.ensure_dirs()
    return settings


def _clean(value: Any) -> Any:
    """JSON has no NaN or Infinity; emit null instead of invalid JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        try:
            return _clean(value.item())
        except (ValueError, AttributeError):
            return value
    return value


def serialize_bars(frame: pd.DataFrame, limit: int | None = None) -> list[dict]:
    """OHLCV frame -> compact records, oldest first."""
    view = frame.tail(limit) if limit else frame
    return [
        {
            "t": stamp.isoformat(),
            "o": _clean(row.open), "h": _clean(row.high), "l": _clean(row.low),
            "c": _clean(row.close), "v": _clean(row.volume),
        }
        for stamp, row in zip(view.index, view.itertuples(index=False), strict=True)
    ]


def _series(index: pd.Index, values: pd.Series) -> list[dict]:
    return [{"t": t.isoformat(), "v": _clean(v)} for t, v in zip(index, values, strict=True)]


def catalog() -> dict:
    """Everything the UI needs to build its controls."""
    settings = bootstrap()
    return {
        "providers": [
            {"id": key, **meta, "available": not meta["needs_key"] or bool(settings.alphavantage_key)}
            for key, meta in PROVIDERS.items()
        ],
        "intervals": INTERVALS,
        "strategies": [
            {
                "id": name,
                "label": name.replace("_", " ").title(),
                "doc": (REGISTRY[name].__doc__ or "").strip().splitlines()[0],
                "params": PARAM_SPEC.get(name, []),
            }
            for name in sorted(REGISTRY)
        ],
        "defaults": {"fee_rate": settings.fee_rate, "slippage_rate": settings.slippage_rate},
        "has_alphavantage_key": bool(settings.alphavantage_key),
        "serverless": bool(os.getenv("VERCEL")),
    }


def fetch_bars(
    provider_id: str, symbol: str, market: str, interval: str, limit: int | None = None
) -> tuple[pd.DataFrame, dict]:
    """Fetch bars plus a small provenance block for the UI."""
    bootstrap()
    provider = get_provider(provider_id)
    kwargs: dict[str, Any] = {"symbol": symbol, "market": market, "interval": interval, "limit": limit}
    if provider_id.startswith(("av", "alpha")):
        kwargs["outputsize"] = "full"
    frame = provider.fetch_ohlcv(**kwargs)

    meta = {
        "provider": provider_id,
        "symbol": symbol.upper(),
        "market": market.upper(),
        "interval": interval,
        "bars": len(frame),
        "start": frame.index[0].isoformat(),
        "end": frame.index[-1].isoformat(),
        "last_close": _clean(float(frame["close"].iloc[-1])),
    }
    limiter = getattr(provider, "limiter", None)
    if limiter is not None:
        meta["quota"] = limiter.snapshot()
    return frame, meta


def backtest_payload(
    provider_id: str = "alphavantage",
    symbol: str = "BTC",
    market: str = "USD",
    interval: str = "daily",
    strategy_name: str = "ema_cross",
    params: dict | None = None,
    capital: float = 10_000.0,
    fee_rate: float | None = None,
    slippage_rate: float | None = None,
    max_points: int = 1500,
) -> dict:
    """Fetch, backtest, and shape everything the dashboard renders."""
    settings = bootstrap()
    frame, meta = fetch_bars(provider_id, symbol, market, interval)

    strategy = build_strategy(strategy_name, **(params or {}))
    result = run_backtest(
        frame,
        strategy,
        initial_capital=capital,
        fee_rate=settings.fee_rate if fee_rate is None else fee_rate,
        slippage_rate=settings.slippage_rate if slippage_rate is None else slippage_rate,
    )

    hold = buy_and_hold(frame, capital)
    hold_return = float(hold.iloc[-1] / hold.iloc[0] - 1.0)

    # Downsample for the wire only; every statistic above is computed on the
    # full series first, so the numbers never depend on the plot resolution.
    step = max(1, len(result.frame) // max_points)
    view = result.frame.iloc[::step]
    hold_view = hold.iloc[::step]

    drawdown = result.equity / result.equity.cummax() - 1.0
    indicators = add_default_indicators(frame).iloc[::step]

    trades = result.trades()
    trade_rows = [
        {
            "t": index.isoformat(),
            "price": _clean(float(row.price)),
            "from": _clean(float(row.from_weight)),
            "to": _clean(float(row.to_weight)),
            "cost": _clean(float(row.cost)),
        }
        for index, row in zip(trades.index, trades.itertuples(index=False), strict=True)
    ]

    return {
        "meta": meta,
        "strategy": {
            "id": strategy_name,
            "name": strategy.name,
            "params": {k: _clean(v) for k, v in strategy.params.items()},
            "warmup": strategy.warmup,
        },
        "costs": {
            "fee_rate": settings.fee_rate if fee_rate is None else fee_rate,
            "slippage_rate": settings.slippage_rate if slippage_rate is None else slippage_rate,
            "capital": capital,
        },
        "metrics": {k: _clean(v) for k, v in result.metrics.to_dict().items()},
        "benchmark": {"hold_return": _clean(hold_return), "edge": _clean(result.metrics.total_return - hold_return)},
        "series": {
            "price": _series(view.index, view["close"]),
            "equity": _series(view.index, view["equity"]),
            "hold": _series(hold_view.index, hold_view),
            "position": _series(view.index, view["position"]),
            "drawdown": _series(view.index, drawdown.iloc[::step]),
            "rsi": _series(indicators.index, indicators["rsi_14"]),
        },
        "trades": trade_rows[-200:],
        "n_trades_total": len(trade_rows),
    }


# HTTP status for each failure mode, so the UI can say something useful.
_STATUS = [
    (ConfigError, 400),
    (QuotaExhaustedError, 429),
    (RateLimitError, 429),
    (InsufficientDataError, 422),
    (ProviderError, 502),
    (ValueError, 400),
]


def error_payload(exc: Exception) -> tuple[int, dict]:
    """Map an exception onto (status, body). Never leaks the API key."""
    for kind, status in _STATUS:
        if isinstance(exc, kind):
            return status, {"error": type(exc).__name__, "message": str(exc)}
    if isinstance(exc, QuantlabError):
        return 500, {"error": type(exc).__name__, "message": str(exc)}
    return 500, {"error": "InternalError", "message": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------- routing

def parse_query(path: str) -> dict[str, str]:
    """Query string -> flat dict (last value wins on repeats)."""
    from urllib.parse import parse_qs, urlsplit

    raw = parse_qs(urlsplit(path).query, keep_blank_values=False)
    return {key: values[-1] for key, values in raw.items() if values}


def coerce_params(strategy_name: str, query: dict[str, str]) -> dict:
    """Pull this strategy's declared params out of the query, typed."""
    params: dict[str, Any] = {}
    for spec in PARAM_SPEC.get(strategy_name, []):
        raw = query.get(spec["name"])
        if raw is None or raw == "":
            continue
        kind = spec["type"]
        if kind == "bool":
            params[spec["name"]] = raw.lower() in ("1", "true", "yes", "on")
        elif kind == "int":
            value = int(float(raw))
            # 0 is the UI's way of switching an optional filter off.
            params[spec["name"]] = None if value == 0 and spec.get("min") == 0 else value
        else:
            params[spec["name"]] = float(raw)
    return params


def _float(query: dict[str, str], key: str, default: float | None) -> float | None:
    raw = query.get(key)
    if raw is None or raw == "":
        return default
    return float(raw)


def route_catalog(_query: dict[str, str]) -> tuple[int, dict]:
    return 200, catalog()


def route_quote(query: dict[str, str]) -> tuple[int, dict]:
    bootstrap()
    provider = get_provider(query.get("provider", "sample"))
    quote = provider.fetch_quote(query.get("symbol", "BTC"), query.get("market", "USD"))
    return 200, {
        "symbol": quote.symbol, "market": quote.market,
        "price": _clean(quote.price), "timestamp": quote.timestamp.isoformat(),
        "source": quote.source, "bid": _clean(quote.bid), "ask": _clean(quote.ask),
        "spread": _clean(quote.spread),
    }


def route_bars(query: dict[str, str]) -> tuple[int, dict]:
    limit_raw = query.get("limit")
    frame, meta = fetch_bars(
        query.get("provider", "sample"),
        query.get("symbol", "BTC"),
        query.get("market", "USD"),
        query.get("interval", "daily"),
        int(limit_raw) if limit_raw else None,
    )
    return 200, {"meta": meta, "bars": serialize_bars(frame, 2000)}


def route_backtest(query: dict[str, str]) -> tuple[int, dict]:
    strategy_name = query.get("strategy", "ema_cross")
    if strategy_name not in REGISTRY:
        raise ValueError(f"Unknown strategy {strategy_name!r}. Available: {', '.join(sorted(REGISTRY))}")
    return 200, backtest_payload(
        provider_id=query.get("provider", "sample"),
        symbol=query.get("symbol", "BTC"),
        market=query.get("market", "USD"),
        interval=query.get("interval", "daily"),
        strategy_name=strategy_name,
        params=coerce_params(strategy_name, query),
        capital=_float(query, "capital", 10_000.0) or 10_000.0,
        fee_rate=_float(query, "fee", None),
        slippage_rate=_float(query, "slippage", None),
    )


ROUTES = {
    "catalog": route_catalog,
    "quote": route_quote,
    "bars": route_bars,
    "backtest": route_backtest,
}


def dispatch(name: str, path: str) -> tuple[int, dict]:
    """Run a named route against a raw request path, converting errors to JSON."""
    route = ROUTES.get(name)
    if route is None:
        return 404, {"error": "NotFound", "message": f"No route {name!r}"}
    try:
        return route(parse_query(path))
    except Exception as exc:  # every failure becomes a JSON body, never a 500 HTML page
        return error_payload(exc)


def serve(request_handler, name: str) -> None:
    """Glue for a ``BaseHTTPRequestHandler`` -- the Vercel Python entry shape."""
    import json

    status, body = dispatch(name, request_handler.path)
    encoded = json.dumps(body, default=str).encode("utf-8")

    request_handler.send_response(status)
    request_handler.send_header("Content-Type", "application/json; charset=utf-8")
    request_handler.send_header("Content-Length", str(len(encoded)))
    # Success is cacheable at the edge; that is what keeps a public URL from
    # spending the Alpha Vantage daily budget once per visitor.
    request_handler.send_header(
        "Cache-Control",
        "public, max-age=60, s-maxage=300, stale-while-revalidate=600" if status == 200 else "no-store",
    )
    request_handler.end_headers()
    request_handler.wfile.write(encoded)
