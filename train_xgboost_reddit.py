import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

features = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change',
    'VIX_Regime', 'SPY_Trend',
    'Reddit_Sentiment_Mean', 'Reddit_Sentiment_Pos', 'Reddit_Sentiment_Neg'
]

all_train = []
all_test  = []

for ticker in tickers:
    df = pd.read_csv(f"{ticker}_features_reddit.csv", index_col="Date")
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df.dropna(inplace=True)
    df['Ticker'] = ticker

    split = int(len(df) * 0.8)
    all_train.append(df.iloc[:split])
    all_test.append(df.iloc[split:])
    print(f"{ticker}: {split} train rows, {len(df)-split} test rows")

train_df = pd.concat(all_train)
test_df  = pd.concat(all_test)

X_train = train_df[features]
y_train = train_df['Target']
X_test  = test_df[features]
y_test  = test_df['Target']

print(f"\nTotal training rows : {len(X_train)}")
print(f"Total testing rows  : {len(X_test)}")

down_count = int((y_train == 0).sum())
up_count   = int((y_train == 1).sum())
ratio      = down_count / up_count
print(f"⚖️  Class ratio: {ratio:.3f}")

model = XGBClassifier(
    n_estimators     = 200,
    learning_rate    = 0.01,
    max_depth        = 3,
    subsample        = 0.7,
    colsample_bytree = 0.7,
    scale_pos_weight = ratio,
    eval_metric      = 'logloss',
    random_state     = 42
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy    = accuracy_score(y_test, predictions)

print(f"\n✅ XGBoost + Reddit Sentiment Trained!")
print(f"📊 Accuracy: {accuracy * 100:.2f}%")
print()
print("📋 Detailed Report:")
print(classification_report(y_test, predictions, target_names=['DOWN', 'UP']))

print("🔍 Feature importance:")
importances = sorted(zip(features, model.feature_importances_), key=lambda x: -x[1])
for feat, imp in importances:
    print(f"   {feat}: {imp*100:.1f}%")

print("\n📈 Accuracy by stock:")
for ticker in tickers:
    mask = test_df['Ticker'] == ticker
    if mask.sum() > 0:
        t_acc = accuracy_score(y_test[mask], model.predict(X_test[mask]))
        print(f"   {ticker}: {t_acc*100:.2f}%")

print("\n📊 Comparison:")
print(f"   XGBoost baseline (no sentiment) : 52.48%")
print(f"   XGBoost + DJIA sentiment         : 49.60%")
print(f"   XGBoost + Reddit sentiment       : {accuracy*100:.2f}%")

with open("xgboost_reddit_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("\n💾 Saved to xgboost_reddit_model.pkl")