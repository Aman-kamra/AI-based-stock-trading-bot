import feedparser
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime, timedelta
import time

analyzer = SentimentIntensityAnalyzer()

# Yahoo Finance RSS feeds per ticker
RSS_FEEDS = {
    "AAPL"  : "https://feeds.finance.yahoo.com/rss/2.0/headline?s=AAPL&region=US&lang=en-US",
    "MSFT"  : "https://feeds.finance.yahoo.com/rss/2.0/headline?s=MSFT&region=US&lang=en-US",
    "GOOGL" : "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GOOGL&region=US&lang=en-US",
    "TSLA"  : "https://feeds.finance.yahoo.com/rss/2.0/headline?s=TSLA&region=US&lang=en-US",
    "AMZN"  : "https://feeds.finance.yahoo.com/rss/2.0/headline?s=AMZN&region=US&lang=en-US",
}

def get_sentiment_score(text):
    """Returns compound sentiment score (-1 = very negative, +1 = very positive)"""
    return analyzer.polarity_scores(text)['compound']

def fetch_news_sentiment(ticker, feed_url):
    print(f"  Fetching news for {ticker}...")
    feed    = feedparser.parse(feed_url)
    records = []

    for entry in feed.entries:
        # Parse date
        try:
            pub_date = datetime(*entry.published_parsed[:6]).strftime("%Y-%m-%d")
        except:
            continue

        # Get sentiment from title + summary
        title    = entry.get('title', '')
        summary  = entry.get('summary', '')
        text     = f"{title}. {summary}"
        score    = get_sentiment_score(text)

        records.append({
            'Date'      : pub_date,
            'Headline'  : title,
            'Sentiment' : score
        })

    df = pd.DataFrame(records)
    if df.empty:
        print(f"  ⚠️  No news found for {ticker}")
        return pd.DataFrame()

    # Average sentiment per day
    daily = df.groupby('Date').agg(
        Sentiment_Mean  = ('Sentiment', 'mean'),
        Sentiment_Min   = ('Sentiment', 'min'),
        Sentiment_Max   = ('Sentiment', 'max'),
        News_Count      = ('Sentiment', 'count')
    ).reset_index()

    print(f"  Found {len(df)} headlines across {len(daily)} days")
    print(f"  Sample headlines:")
    for _, row in df.head(3).iterrows():
        print(f"    [{row['Sentiment']:+.2f}] {row['Headline'][:80]}")

    return daily

# --- FETCH FOR ALL TICKERS ---
print("Fetching news sentiment from Yahoo Finance RSS...\n")

all_sentiment = {}
for ticker, url in RSS_FEEDS.items():
    daily = fetch_news_sentiment(ticker, url)
    if not daily.empty:
        daily.to_csv(f"{ticker}_sentiment.csv", index=False)
        all_sentiment[ticker] = daily
        print(f"  Saved {ticker}_sentiment.csv\n")
    time.sleep(1)   # polite delay between requests

print("✅ Sentiment collection done!")
print(f"\nSummary:")
for ticker, df in all_sentiment.items():
    avg = df['Sentiment_Mean'].mean()
    print(f"  {ticker}: {len(df)} days of data | avg sentiment: {avg:+.3f}")