.PHONY: install test lint web quota fetch backtest compare live clean

install:
	python3 -m venv .venv && .venv/bin/pip install -e ".[all]"

test:
	.venv/bin/pytest

lint:
	.venv/bin/ruff check src tests scripts api

web:
	.venv/bin/python scripts/dev_server.py

quota:
	.venv/bin/quantlab quota

fetch:
	.venv/bin/quantlab fetch --interval daily --out data/btc_daily.csv

backtest:
	.venv/bin/quantlab backtest --csv data/btc_daily.csv --strategy ema_cross

compare:
	.venv/bin/quantlab compare --csv data/btc_daily.csv

live:
	.venv/bin/quantlab live --provider ccxt --interval 1min --poll 60

clean:
	rm -rf .pytest_cache .ruff_cache .cache **/__pycache__
