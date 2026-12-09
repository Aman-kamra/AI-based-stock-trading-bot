import yfinance as yf

# Stock tickers
tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

for ticker in tickers:
    print(f"Downloading {ticker}...")
    stock = yf.download(ticker, period="20y", interval="1d")
    stock.to_csv(f"{ticker}_data.csv")
    print(f"   Saved {ticker}_data.csv ({len(stock)} rows)")

# Market-wide data
print("\nDownloading VIX (fear index)...")
vix = yf.download("^VIX", period="20y", interval="1d")
vix.to_csv("VIX_data.csv")
print(f"   Saved VIX_data.csv ({len(vix)} rows)")

print("Downloading SPY (S&P 500 ETF)...")
spy = yf.download("SPY", period="20y", interval="1d")
spy.to_csv("SPY_data.csv")
print(f"   Saved SPY_data.csv ({len(spy)} rows)")

print("\n✅ All data downloaded!")