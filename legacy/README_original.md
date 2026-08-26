# Project 7: High-Frequency Crypto Trading Bot (DeepRL)

## Overview
This project implements an autonomous trading bot that uses **Deep Reinforcement Learning (PPO)** to trade cryptocurrencies. It connects to live data sources (Binance/Yahoo Finance) to fetch market data and executes trades in a simulated environment.

## Key Features
- **Live Data Ingestion**: Fetches real-time OHLCV data using `ccxt` and `yfinance`.
- **Custom Gym Environment**: Implements a standard OpenAI Gym environment (`CryptoTradingEnv`) representing the market, including fee simulation and technical indicators (RSI, MACD).
- **Deep RL Agent**: Uses **Proximal Policy Optimization (PPO)** from Stable-Baselines3 to learn a profitable trading strategy.
- **Backtesting Engine**: Simulates the trained agent's performance on historical data.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the training and backtesting pipeline:
   ```bash
   python main.py
   ```

## Architecture
- `data_feed.py`: Handles API connections and data normalization.
- `trading_env.py`: The simulation environment where the agent learns.
- `main.py`: Orchestrates training, saving the model, and backtesting.
