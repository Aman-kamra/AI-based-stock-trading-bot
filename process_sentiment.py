import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

print("Loading Combined_News_DJIA.csv...")
df = pd.read_csv("Combined_News_DJIA.csv")

# Columns: Date, Label, Top1...Top25
headline_cols = [f"Top{i}" for i in range(1, 26)]

print(f"Total rows: {len(df)}")
print(f"Date range: {df['Date'].min()} → {df['Date'].max()}")
print("Processing sentiment scores...")

records = []
for _, row in df.iterrows():
    date = row['Date']

    # Combine all 25 headlines into one day's sentiment
    scores = []
    for col in headline_cols:
        headline = str(row[col])

        # Clean the b'...' format
        headline = headline.strip("b'\"").replace("\\n", " ")

        if headline and headline != 'nan':
            score = analyzer.polarity_scores(headline)['compound']
            scores.append(score)

    if scores:
        records.append({
            'Date'             : date,
            'Sentiment_Mean'   : sum(scores) / len(scores),
            'Sentiment_Pos'    : sum(s for s in scores if s > 0.05) / len(scores),
            'Sentiment_Neg'    : sum(s for s in scores if s < -0.05) / len(scores),
            'Sentiment_Bullish': sum(1 for s in scores if s > 0.2) / len(scores),
            'News_Count'       : len(scores)
        })

sentiment_df = pd.DataFrame(records)
sentiment_df.to_csv("market_sentiment.csv", index=False)

print(f"\n✅ Done!")
print(f"Date range : {sentiment_df['Date'].min()} → {sentiment_df['Date'].max()}")
print(f"Total days : {len(sentiment_df)}")
print(f"\nSample output:")
print(sentiment_df.head(5).to_string())