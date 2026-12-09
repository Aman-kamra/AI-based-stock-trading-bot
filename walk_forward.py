import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import numpy as np

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

features = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change'
]

all_dfs = []
for ticker in tickers:
    df = pd.read_csv(f"{ticker}_features.csv", index_col="Date")
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df.dropna(inplace=True)
    df['Ticker'] = ticker
    all_dfs.append(df)

combined = pd.concat(all_dfs).sort_index()

# --- WALK FORWARD SETTINGS ---
# Each fold: 3 years train, 1 year test, slide forward 1 year at a time
total_rows  = len(combined)
fold_size   = 252        # ~1 year of trading days
train_years = 3          # train on 3 years
min_train   = 252 * train_years

print(f"Total rows: {total_rows}")
print(f"Fold size (test): {fold_size} rows (~1 year)")
print(f"Min training size: {min_train} rows (~{train_years} years)")
print()

fold_accuracies = []
fold = 1

for start in range(min_train, total_rows - fold_size, fold_size):
    train_data = combined.iloc[start - min_train : start]
    test_data  = combined.iloc[start : start + fold_size]

    X_train = train_data[features]
    y_train = train_data['Target']
    X_test  = test_data[features]
    y_test  = test_data['Target']

    # Skip if not enough data
    if len(X_train) < min_train or len(X_test) < 50:
        continue

    down_count = int((y_train == 0).sum())
    up_count   = int((y_train == 1).sum())
    ratio      = down_count / up_count if up_count > 0 else 1.0

    model = XGBClassifier(
        n_estimators     = 300,
        learning_rate    = 0.05,
        max_depth        = 4,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        scale_pos_weight = ratio,
        eval_metric      = 'logloss',
        random_state     = 42
    )
    model.fit(X_train, y_train)

    preds    = model.predict(X_test)
    accuracy = accuracy_score(y_test, preds)
    fold_accuracies.append(accuracy)

    print(f"Fold {fold:02d} | Train rows: {len(X_train)} | Test rows: {len(X_test)} | Accuracy: {accuracy*100:.2f}%")
    fold += 1

print()
print("=" * 55)
print(f"✅ Walk-Forward Complete — {len(fold_accuracies)} folds tested")
print(f"📊 Average Accuracy : {np.mean(fold_accuracies)*100:.2f}%")
print(f"📈 Best  Fold       : {max(fold_accuracies)*100:.2f}%")
print(f"📉 Worst Fold       : {min(fold_accuracies)*100:.2f}%")
print(f"📏 Std Deviation    : {np.std(fold_accuracies)*100:.2f}%")
print("=" * 55)