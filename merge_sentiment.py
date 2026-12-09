import pandas as pd

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

# Load market sentiment
print("Loading market sentiment...")
sentiment = pd.read_csv("market_sentiment.csv")
sentiment['Date'] = pd.to_datetime(sentiment['Date'])
print(f"Sentiment: {len(sentiment)} days ({sentiment['Date'].min().date()} → {sentiment['Date'].max().date()})")

for ticker in tickers:
    print(f"\nMerging {ticker}...")

    # Load features
    df = pd.read_csv(f"{ticker}_features.csv", index_col="Date", parse_dates=True)
    df.index = pd.to_datetime(df.index)

    # Merge on date
    merged = df.merge(sentiment, left_index=True, right_on='Date', how='inner')
    merged.set_index('Date', inplace=True)

    print(f"  Price data rows    : {len(df)}")
    print(f"  After merge rows   : {len(merged)}")
    print(f"  Date range         : {merged.index.min().date()} → {merged.index.max().date()}")
    print(f"  Columns            : {merged.columns.tolist()}")

    merged.to_csv(f"{ticker}_features_sentiment.csv")
    print(f"  Saved {ticker}_features_sentiment.csv")

print("\n✅ All merged!")