import pandas as pd

def load_ohlcv(ticker):
    df = pd.read_csv(f"{ticker}_data.csv", skiprows=2)
    df.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
    df.set_index('Date', inplace=True)
    df = df.apply(pd.to_numeric, errors='coerce')
    df.dropna(inplace=True)
    return df

# --- LOAD MARKET DATA ONCE ---
print("Loading VIX...")
vix = load_ohlcv("VIX")
vix_features = pd.DataFrame(index=vix.index)
vix_features['VIX_Close']    = vix['Close']
vix_features['VIX_Change']   = vix['Close'].pct_change() * 100
vix_features['VIX_High']     = vix['Close'].rolling(10).max()
vix_features['VIX_Regime']   = (vix['Close'] > 20).astype(int)  # 1=fear, 0=calm

print("Loading SPY...")
spy = load_ohlcv("SPY")
spy_features = pd.DataFrame(index=spy.index)
spy_features['SPY_Return']     = spy['Close'].pct_change() * 100
spy_features['SPY_SMA20']      = spy['Close'].rolling(20).mean()
spy_features['SPY_Trend']      = (spy['Close'] > spy_features['SPY_SMA20']).astype(int)  # 1=uptrend
spy_features['SPY_Momentum5']  = spy['Close'].pct_change(5) * 100

market = pd.concat([vix_features, spy_features], axis=1).dropna()

# --- PROCESS EACH STOCK ---
tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

for ticker in tickers:
    print(f"\nProcessing {ticker}...")
    df = load_ohlcv(ticker)

    # Original 8 features
    sma_20 = df['Close'].rolling(20).mean()
    df['Price_SMA20_Ratio'] = df['Close'] / sma_20

    df['Momentum_10'] = df['Close'].pct_change(10) * 100

    delta = df['Close'].diff()
    gain  = delta.where(delta > 0, 0).rolling(14).mean()
    loss  = -delta.where(delta < 0, 0).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss))

    ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
    macd   = ema_12 - ema_26
    df['MACD_Diff'] = macd - macd.ewm(span=9, adjust=False).mean()

    daily_return      = df['Close'].pct_change() * 100
    df['Volatility_10'] = daily_return.rolling(10).std()
    df['Daily_Range']   = ((df['High'] - df['Low']) / df['Close']) * 100
    df['Volume_Spike']  = df['Volume'] / df['Volume'].rolling(20).mean()
    df['Price_Change']  = daily_return

    # Merge market features
    df = df.join(market, how='inner')

    df.dropna(inplace=True)
    df.to_csv(f"{ticker}_features.csv")
    print(f"   Saved {ticker}_features.csv ({len(df)} rows)")

print("\n✅ All features done!")