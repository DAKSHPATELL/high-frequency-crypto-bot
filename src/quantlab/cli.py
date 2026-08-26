"""Command-line interface: ``python -m quantlab <command>`` or ``quantlab <command>``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from quantlab.backtest import buy_and_hold, compare, run_backtest
from quantlab.config import get_settings
from quantlab.errors import QuantlabError
from quantlab.providers import get_provider
from quantlab.strategies import REGISTRY, build_strategy


def _parse_params(pairs: list[str] | None) -> dict:
    """Turn ``["fast=5", "allow_short=true"]`` into a typed dict."""
    params: dict = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--param expects key=value, got {pair!r}")
        key, _, raw = pair.partition("=")
        key, raw = key.strip(), raw.strip()
        low = raw.lower()
        if low in ("true", "false"):
            params[key] = low == "true"
        elif low in ("none", "null", ""):
            params[key] = None
        else:
            try:
                params[key] = int(raw)
            except ValueError:
                try:
                    params[key] = float(raw)
                except ValueError:
                    params[key] = raw
    return params


def _load_frame(args) -> pd.DataFrame:
    """Bars from a local CSV if given, otherwise from the chosen provider."""
    if getattr(args, "csv", None):
        frame = pd.read_csv(args.csv, index_col=0, parse_dates=True)
        frame.columns = [c.lower() for c in frame.columns]
        if frame.index.tz is None:
            frame.index = frame.index.tz_localize("UTC")
        return frame

    provider = get_provider(args.provider)
    kwargs = {"symbol": args.symbol, "market": args.market, "interval": args.interval, "limit": args.limit}
    if args.provider.lower().startswith(("av", "alpha")):
        kwargs["outputsize"] = args.outputsize
    return provider.fetch_ohlcv(**kwargs)


# ------------------------------------------------------------------ commands


def cmd_quote(args) -> int:
    quote = get_provider(args.provider).fetch_quote(args.symbol, args.market)
    print(f"{quote.symbol}/{quote.market}  {quote.price:,.2f}")
    print(f"  as of  {quote.timestamp:%Y-%m-%d %H:%M:%S %Z}")
    print(f"  source {quote.source}")
    if quote.bid is not None and quote.ask is not None:
        print(f"  bid/ask {quote.bid:,.2f} / {quote.ask:,.2f}  (spread {quote.spread:,.2f})")
    return 0


def cmd_fetch(args) -> int:
    frame = _load_frame(args)
    print(f"{len(frame)} bars  {frame.index[0]:%Y-%m-%d %H:%M} -> {frame.index[-1]:%Y-%m-%d %H:%M} UTC")
    print(frame.tail(args.tail).to_string())
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out)
        print(f"\nsaved -> {out}")
    return 0


def cmd_backtest(args) -> int:
    settings = get_settings()
    frame = _load_frame(args)
    strategy = build_strategy(args.strategy, **_parse_params(args.param))

    result = run_backtest(
        frame, strategy,
        initial_capital=args.capital,
        fee_rate=args.fee if args.fee is not None else settings.fee_rate,
        slippage_rate=args.slippage if args.slippage is not None else settings.slippage_rate,
    )

    print(result.summary())

    hold = buy_and_hold(frame, args.capital)
    hold_return = float(hold.iloc[-1] / hold.iloc[0] - 1)
    edge = result.metrics.total_return - hold_return
    print(f"\n  Buy & hold     {hold_return * 100:>8.2f}%")
    print(f"  Edge vs hold   {edge * 100:>+8.2f}%  <- the number that matters")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        result.frame.to_csv(out)
        print(f"\nsaved per-bar detail -> {out}")
    if args.json:
        print("\n" + json.dumps(result.metrics.to_dict(), indent=2, default=float))
    return 0


def cmd_compare(args) -> int:
    settings = get_settings()
    frame = _load_frame(args)
    fee = args.fee if args.fee is not None else settings.fee_rate
    slip = args.slippage if args.slippage is not None else settings.slippage_rate

    results = {}
    for name in sorted(REGISTRY):
        try:
            results[name] = run_backtest(
                frame, build_strategy(name), initial_capital=args.capital,
                fee_rate=fee, slippage_rate=slip,
            )
        except QuantlabError as exc:
            print(f"  skipped {name}: {exc}")

    if not results:
        print("No strategy could run on this data. Try a longer history.")
        return 1

    table = compare(results)[
        ["total_return", "sharpe", "max_drawdown", "win_rate", "n_trades", "exposure"]
    ]
    hold = buy_and_hold(frame, args.capital)
    print(f"\n{len(frame)} bars  {frame.index[0]:%Y-%m-%d %H:%M} -> {frame.index[-1]:%Y-%m-%d %H:%M} UTC")
    print(f"Buy & hold total return: {float(hold.iloc[-1] / hold.iloc[0] - 1) * 100:.2f}%\n")
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))
    return 0


def cmd_live(args) -> int:
    from quantlab.live import LiveRunner, PaperBroker

    settings = get_settings()
    runner = LiveRunner(
        provider=get_provider(args.provider),
        strategy=build_strategy(args.strategy, **_parse_params(args.param)),
        broker=PaperBroker(
            initial_capital=args.capital,
            fee_rate=args.fee if args.fee is not None else settings.fee_rate,
            slippage_rate=args.slippage if args.slippage is not None else settings.slippage_rate,
        ),
        symbol=args.symbol, market=args.market, interval=args.interval,
        poll_seconds=args.poll, history_bars=args.limit,
        log_path=Path(args.log) if args.log else settings.data_dir / "live_session.jsonl",
        max_ticks=args.max_ticks,
    )
    broker = runner.run()
    if broker.fills:
        print("\nFills:")
        print(runner.report().to_string(index=False))
    return 0


def cmd_quota(args) -> int:
    from quantlab.providers import AlphaVantageProvider

    snapshot = AlphaVantageProvider().quota()
    print(json.dumps(snapshot, indent=2))
    remaining = snapshot["remaining_today"]
    if remaining == 0:
        print("\nBudget spent for today (UTC). Cached data still works; resets at 00:00 UTC.")
    else:
        print(f"\n{remaining} Alpha Vantage requests left today.")
    return 0


def cmd_cache(args) -> int:
    from quantlab.cache import DataFrameCache

    if args.clear:
        removed = DataFrameCache(get_settings().cache_dir).clear()
        print(f"Cleared {removed} cached frame(s).")
        return 0
    cache_dir = get_settings().cache_dir
    entries = sorted(cache_dir.glob("*.csv")) if cache_dir.is_dir() else []
    print(f"{len(entries)} cached frame(s) in {cache_dir}")
    for entry in entries:
        meta_path = entry.with_suffix("").with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        params = meta.get("params", {})
        print(f"  {entry.stem}  rows={meta.get('rows', '?'):>6}  {params}")
    return 0


def cmd_strategies(args) -> int:
    print("Available strategies:\n")
    for name, cls in sorted(REGISTRY.items()):
        doc = (cls.__doc__ or "").strip().splitlines()[0]
        print(f"  {name:<20} {doc}")
    print("\nOverride parameters with --param key=value (repeatable).")
    return 0


# -------------------------------------------------------------------- parser


def _add_data_args(parser: argparse.ArgumentParser, *, with_outputsize: bool = True) -> None:
    parser.add_argument("--provider", default="alphavantage", help="alphavantage | ccxt[:exchange]")
    parser.add_argument("--symbol", default="BTC", help="Base asset, e.g. BTC")
    parser.add_argument("--market", default="USD", help="Quote currency, e.g. USD")
    parser.add_argument("--interval", default="daily",
                        help="1min|5min|15min|30min|60min|daily|weekly|monthly")
    parser.add_argument("--limit", type=int, default=None, help="Keep only the last N bars")
    parser.add_argument("--csv", help="Read bars from a CSV instead of the network")
    if with_outputsize:
        parser.add_argument("--outputsize", default="full", choices=["compact", "full"],
                            help="Alpha Vantage intraday depth (same request cost)")


def _add_cost_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument("--fee", type=float, default=None, help="Fee per side, e.g. 0.001 = 10bps")
    parser.add_argument("--slippage", type=float, default=None, help="Slippage per side")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantlab",
        description="Crypto trading algorithm lab: live data, backtests, paper trading.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  quantlab quota\n"
            "  quantlab quote --symbol BTC\n"
            "  quantlab fetch --interval daily --out data/btc.csv\n"
            "  quantlab backtest --csv data/btc.csv --strategy ema_cross --param fast=8 --param slow=21\n"
            "  quantlab compare --csv data/btc.csv\n"
            "  quantlab live --provider ccxt --interval 1min --poll 60\n"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("quote", help="Print the current price")
    p.add_argument("--provider", default="alphavantage")
    p.add_argument("--symbol", default="BTC")
    p.add_argument("--market", default="USD")
    p.set_defaults(func=cmd_quote)

    p = sub.add_parser("fetch", help="Download OHLCV bars")
    _add_data_args(p)
    p.add_argument("--out", help="Write the frame to this CSV")
    p.add_argument("--tail", type=int, default=10)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("backtest", help="Backtest one strategy")
    _add_data_args(p)
    _add_cost_args(p)
    p.add_argument("--strategy", default="ema_cross", choices=sorted(REGISTRY))
    p.add_argument("--param", action="append", help="key=value, repeatable")
    p.add_argument("--out", help="Write per-bar detail to this CSV")
    p.add_argument("--json", action="store_true", help="Also print metrics as JSON")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("compare", help="Backtest every strategy side by side")
    _add_data_args(p)
    _add_cost_args(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("live", help="Paper-trade against live data")
    _add_data_args(p, with_outputsize=False)
    _add_cost_args(p)
    p.add_argument("--strategy", default="ema_cross", choices=sorted(REGISTRY))
    p.add_argument("--param", action="append")
    p.add_argument("--poll", type=float, default=60.0, help="Seconds between polls")
    p.add_argument("--log", help="JSONL tick log path")
    p.add_argument("--max-ticks", type=int, default=None)
    p.set_defaults(func=cmd_live, limit=500)

    p = sub.add_parser("quota", help="Show the Alpha Vantage daily budget")
    p.set_defaults(func=cmd_quota)

    p = sub.add_parser("cache", help="Inspect or clear the on-disk cache")
    p.add_argument("--clear", action="store_true")
    p.set_defaults(func=cmd_cache)

    p = sub.add_parser("strategies", help="List available strategies")
    p.set_defaults(func=cmd_strategies)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except QuantlabError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
