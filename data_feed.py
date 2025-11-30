import ccxt
import pandas as pd
import time
import asyncio
import yfinance as yf

class DataFeed:
    def __init__(self, symbol='BTC/USDT', exchange_id='binance'):
        self.symbol = symbol
        self.exchange_id = exchange_id
        self.exchange = getattr(ccxt, exchange_id)()
        
    def fetch_historical_data(self, limit=100):
        """
        Fetches historical OHLCV data for initial training/backtesting.
        Uses CCXT public API (no keys needed for public data).
        """
        print(f"Fetching historical data for {self.symbol} from {self.exchange_id}...")
        try:
            ohlcv = self.exchange.fetch_ohlcv(self.symbol, timeframe='1m', limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            print(f"CCXT Error: {e}. Falling back to Yahoo Finance...")
            # Fallback to Yahoo Finance if CCXT fails (e.g. rate limits or connectivity)
            ticker = self.symbol.replace('/', '-')
            if 'USDT' in ticker: ticker = ticker.replace('USDT', 'USD')
            data = yf.download(ticker, period='1d', interval='1m', progress=False)
            data.reset_index(inplace=True)
            data.columns = [c.lower() for c in data.columns]
            return data

    async def watch_ticker(self):
        """
        Simulates a WebSocket connection by polling frequently.
        Real HFT would use actual WebSockets (ccxt.pro), but that requires API keys.
        """
        print(f"Starting live feed for {self.symbol}...")
        while True:
            try:
                ticker = self.exchange.fetch_ticker(self.symbol)
                price = ticker['last']
                print(f"🔴 LIVE: {self.symbol} | Price: {price}")
                yield price
            except Exception as e:
                print(f"Feed Error: {e}")
            
            await asyncio.sleep(1) # Poll every second

if __name__ == "__main__":
    feed = DataFeed()
    df = feed.fetch_historical_data()
    print(df.head())
    
    # Test Async Feed
    async def test():
        async for price in feed.watch_ticker():
            if price > 0: break # Just test one
    asyncio.run(test())
