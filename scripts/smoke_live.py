#!/usr/bin/env python3
"""Verify a real Alpha Vantage key end to end.

Spends exactly 2 of the 25 daily requests: one realtime quote, one daily
history. Everything after that runs on the fetched data, offline.

    python scripts/smoke_live.py
    python scripts/smoke_live.py --symbol ETH --market EUR
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantlab.backtest import buy_and_hold, run_backtest  # noqa: E402
from quantlab.config import get_settings  # noqa: E402
from quantlab.errors import QuantlabError  # noqa: E402
from quantlab.indicators import add_default_indicators  # noqa: E402
from quantlab.providers import AlphaVantageProvider  # noqa: E402
from quantlab.strategies import build_strategy  # noqa: E402


def step(number: int, title: str) -> None:
    print(f"\n{'=' * 62}\n{number}. {title}\n{'=' * 62}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="BTC")
    parser.add_argument("--market", default="USD")
    parser.add_argument("--strategy", default="ema_cross")
    args = parser.parse_args()

    step(1, "Configuration")
    settings = get_settings()
    try:
        key = settings.require_key()
    except QuantlabError as exc:
        print(f"FAIL: {exc}")
        return 1
    print(f"  key loaded      {key[:4]}...{key[-2:]}  ({len(key)} chars)")
    print(f"  daily limit     {settings.av_daily_limit}")
    print(f"  cache dir       {settings.cache_dir}")

    provider = AlphaVantageProvider(settings=settings)

    step(2, "Quota before")
    snapshot = provider.quota()
    print(f"  used today      {snapshot['used_today']}/{snapshot['daily_limit']}")
    if snapshot["remaining_today"] < 2:
        print("  FAIL: fewer than 2 requests left today. Retry after 00:00 UTC.")
        return 1

    step(3, "Realtime quote  [1 request]")
    quote = provider.fetch_quote(args.symbol, args.market)
    print(f"  {quote.symbol}/{quote.market}   {quote.price:,.2f}")
    print(f"  as of           {quote.timestamp:%Y-%m-%d %H:%M:%S %Z}")
    if quote.bid and quote.ask:
        print(f"  bid/ask         {quote.bid:,.2f} / {quote.ask:,.2f}")

    step(4, "Daily history  [1 request]")
    frame = provider.fetch_ohlcv(args.symbol, args.market, interval="daily")
    print(f"  bars            {len(frame)}")
    print(f"  range           {frame.index[0]:%Y-%m-%d} -> {frame.index[-1]:%Y-%m-%d}")
    print(f"  last close      {frame['close'].iloc[-1]:,.2f}")

    step(5, "Indicators  [0 requests]")
    enriched = add_default_indicators(frame)
    last = enriched.iloc[-1]
    print(f"  RSI(14)         {last['rsi_14']:.1f}")
    print(f"  EMA 12 / 26     {last['ema_fast']:,.2f} / {last['ema_slow']:,.2f}")
    print(f"  ATR(14)         {last['atr_14']:,.2f}")

    step(6, "Backtest  [0 requests]")
    strategy = build_strategy(args.strategy)
    if len(frame) <= strategy.warmup:
        print(f"  skipped: need >{strategy.warmup} bars, have {len(frame)}")
    else:
        result = run_backtest(frame, strategy)
        print(result.summary())
        hold = buy_and_hold(frame)
        print(f"\n  Buy & hold     {float(hold.iloc[-1] / hold.iloc[0] - 1) * 100:>8.2f}%")

    step(7, "Quota after")
    after = provider.quota()
    print(f"  used today      {after['used_today']}/{after['daily_limit']}")
    print(f"  remaining       {after['remaining_today']}")

    print("\nOK - the key works end to end.\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except QuantlabError as exc:
        print(f"\nFAIL: {exc}")
        raise SystemExit(1) from None
