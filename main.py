import pandas as pd
from stable_baselines3 import PPO
from trading_env import CryptoTradingEnv
from data_feed import DataFeed
import os

def train_agent():
    print("--- Phase 1: Data Acquisition ---")
    feed = DataFeed(symbol='BTC/USDT')
    df = feed.fetch_historical_data(limit=500)
    
    if len(df) < 50:
        print("Not enough data to train. Exiting.")
        return

    print(f"Data acquired: {len(df)} candles.")

    print("--- Phase 2: Training RL Agent (PPO) ---")
    env = CryptoTradingEnv(df)
    
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=10000)
    
    os.makedirs("models", exist_ok=True)
    model.save("models/ppo_crypto_trader")
    print("Model saved to models/ppo_crypto_trader.zip")
    
    return model, env

def backtest(model, env):
    print("--- Phase 3: Backtesting ---")
    obs, _ = env.reset()
    done = False
    while not done:
        action, _states = model.predict(obs)
        obs, reward, done, truncated, info = env.step(action)
        env.render()
    
    print("Backtest Complete.")

if __name__ == "__main__":
    model, env = train_agent()
    if model:
        backtest(model, env)
