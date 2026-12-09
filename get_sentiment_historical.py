import requests
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import time
import os

API_KEY  = "GJKCYY5TQVCEKXNY"
analyzer = SentimentIntensityAnalyzer()

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

def fetch_news(ticker):
    print(f"\nFetching news for {ticker}...")
    url = (
        f"https://www.alphavantage.co/query"
        f"?function=NEWS_SENTIMENT"
        f"&tickers={ticker}"
        f"&limit=1000"
        f"&apikey={API_KEY}"
    )
    response = requests.get(url)
    data     = response.json()

    if "feed" not in data:
        print(f"  ⚠️  No data returned for {ticker}")
        print(f"  Response: {data}")
        return pd.DataFrame()

    records = []
    for article in data["feed"]:
        # Date
        raw_date = article.get("time_published", "")
        date     = raw_date[:8]  # YYYYMMDD
        date     = f"{date[:4]}-{date[4:6]}-{date[6:8]}"

        # Headline + summary
        title   = article.get("title", "")
        summary = article.get("summary", "")
        text    = f"{title}. {summary}"

        # VADER sentiment
        score = analyzer.polarity_scores(text)['compound']

        # Alpha Vantage also gives its own sentiment score
        av_score = float(article.get("overall_sentiment_score", 0))

        records.append({
            'Date'      : date,
            'Headline'  : title,
            'VADER'     : score,
            'AV_Score'  : av_score,
        })

    df = pd.DataFrame(records)
    print(f"  Found {len(df)} articles")

    if df.empty:
        return pd.DataFrame()

    # Show sample
    print(f"  Sample headlines:")
    for _, row in df.head(3).iterrows():
        print(f"    [{row['VADER']:+.2f}] {row['Headline'][:75]}")

    # Daily averages
    daily = df.groupby('Date').agg(
        Sentiment_Mean  = ('VADER',    'mean'),
        Sentiment_Std   = ('VADER',    'std'),
        AV_Score_Mean   = ('AV_Score', 'mean'),
        News_Count      = ('VADER',    'count')
    ).reset_index()

    daily['Sentiment_Std'] = daily['Sentiment_Std'].fillna(0)

    print(f"  Date range: {daily['Date'].min()} → {daily['Date'].max()}")
    print(f"  Days with news: {len(daily)}")
    print(f"  Avg daily sentiment: {daily['Sentiment_Mean'].mean():+.3f}")

    return daily

# --- FETCH ALL TICKERS ---
print("=" * 55)
print("Fetching historical news sentiment via Alpha Vantage")
print("=" * 55)

for ticker in tickers:
    daily = fetch_news(ticker)

    if not daily.empty:
        daily.to_csv(f"{ticker}_sentiment_historical.csv", index=False)
        print(f"  ✅ Saved {ticker}_sentiment_historical.csv")
    else:
        print(f"  ❌ No data saved for {ticker}")

    # Respect API rate limit (5 calls/min)
    print(f"  Waiting 15 seconds before next call...")
    time.sleep(15)

print("\n✅ All done!")
print("\nFiles saved:")
for ticker in tickers:
    fname = f"{ticker}_sentiment_historical.csv"
    if os.path.exists(fname):
        df = pd.read_csv(fname)
        print(f"  {fname}: {len(df)} days of sentiment data")