import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

print("Loading RedditNews.csv...")
df = pd.read_csv("RedditNews.csv")

print(f"Total headlines: {len(df)}")
print(f"Date range: {df['Date'].min()} → {df['Date'].max()}")
print("Processing VADER sentiment...\n")

# Score each headline
scores = []
for _, row in df.iterrows():
    date    = row['Date']
    headline = str(row['News'])
    score   = analyzer.polarity_scores(headline)['compound']
    scores.append({'Date': date, 'Sentiment': score, 'Headline': headline})

scores_df = pd.DataFrame(scores)

# Daily aggregation
daily = scores_df.groupby('Date').agg(
    Reddit_Sentiment_Mean   = ('Sentiment', 'mean'),
    Reddit_Sentiment_Pos    = ('Sentiment', lambda x: (x > 0.05).sum() / len(x)),
    Reddit_Sentiment_Neg    = ('Sentiment', lambda x: (x < -0.05).sum() / len(x)),
    Reddit_Headlines_Count  = ('Sentiment', 'count')
).reset_index()

print("Sample output:")
print(daily.head(10).to_string())
print(f"\n✅ Done!")
print(f"Date range: {daily['Date'].min()} → {daily['Date'].max()}")
print(f"Total days with Reddit news: {len(daily)}")
print(f"Avg daily sentiment: {daily['Reddit_Sentiment_Mean'].mean():+.3f}")

daily.to_csv("reddit_sentiment.csv", index=False)
print("Saved reddit_sentiment.csv")