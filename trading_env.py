import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from ta.trend import SMAIndicator, MACD
from ta.momentum import RSIIndicator

class CryptoTradingEnv(gym.Env):
    """
    A custom Gymnasium environment for Crypto Trading.
    """
    def __init__(self, df, initial_balance=10000):
        super(CryptoTradingEnv, self).__init__()
        
        self.df = df
        self.initial_balance = initial_balance
        
        # Action Space: 0=Hold, 1=Buy, 2=Sell
        self.action_space = spaces.Discrete(3)
        
        # Observation Space: [Close, RSI, MACD, Balance, Position]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
        
        # Calculate Indicators
        self._add_indicators()
        
        self.reset()

    def _add_indicators(self):
        # RSI
        rsi = RSIIndicator(close=self.df['close'], window=14)
        self.df['rsi'] = rsi.rsi()
        
        # MACD
        macd = MACD(close=self.df['close'])
        self.df['macd'] = macd.macd()
        
        # Fill NaNs
        self.df.fillna(0, inplace=True)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.balance = self.initial_balance
        self.crypto_held = 0
        self.net_worth = self.initial_balance
        self.current_step = 0
        
        return self._next_observation(), {}

    def _next_observation(self):
        obs = np.array([
            self.df.loc[self.current_step, 'close'],
            self.df.loc[self.current_step, 'rsi'],
            self.df.loc[self.current_step, 'macd'],
            self.balance,
            self.crypto_held
        ], dtype=np.float32)
        return obs

    def step(self, action):
        current_price = self.df.loc[self.current_step, 'close']
        
        # Execute Action
        if action == 1: # Buy
            # Buy with 10% of balance
            amount_to_invest = self.balance * 0.1
            if amount_to_invest > 10:
                crypto_bought = amount_to_invest / current_price
                self.balance -= amount_to_invest
                self.crypto_held += crypto_bought
                
        elif action == 2: # Sell
            # Sell all
            if self.crypto_held > 0:
                self.balance += self.crypto_held * current_price
                self.crypto_held = 0
        
        # Update State
        self.current_step += 1
        
        # Calculate Reward (Change in Net Worth)
        new_net_worth = self.balance + (self.crypto_held * current_price)
        reward = new_net_worth - self.net_worth
        self.net_worth = new_net_worth
        
        # Check Done
        done = self.current_step >= len(self.df) - 1
        
        return self._next_observation(), reward, done, False, {}

    def render(self, mode='human'):
        print(f"Step: {self.current_step}, Net Worth: {self.net_worth:.2f}")
