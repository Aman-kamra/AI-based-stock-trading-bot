import pandas as pd

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

print("Loading Reddit sentiment...")
sentiment = pd.read_csv("reddit_sentiment.csv")
sentiment['Date'] = pd.to_datetime(sentiment['Date'])
print(f"Sentiment: {len(sentiment)} days ({sentiment['Date'].min().date()} → {sentiment['Date'].max().date()})")

for ticker in tickers:
    print(f"\nMerging {ticker}...")

    df = pd.read_csv(f"{ticker}_features.csv", index_col="Date", parse_dates=True)
    df.index = pd.to_datetime(df.index)

    merged = df.merge(sentiment, left_index=True, right_on='Date', how='inner')
    merged.set_index('Date', inplace=True)

    print(f"  Price data rows  : {len(df)}")
    print(f"  After merge rows : {len(merged)}")
    print(f"  Date range       : {merged.index.min().date()} → {merged.index.max().date()}")

    merged.to_csv(f"{ticker}_features_reddit.csv")
    print(f"  Saved {ticker}_features_reddit.csv")

print("\n✅ All merged!")