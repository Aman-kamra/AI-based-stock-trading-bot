import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import accuracy_score
import pickle

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

features = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change'
]

# --- LOAD ALL STOCKS ---
all_dfs = []
for ticker in tickers:
    df = pd.read_csv(f"{ticker}_features.csv", index_col="Date")
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df.dropna(inplace=True)
    all_dfs.append(df)

combined = pd.concat(all_dfs)

X = combined[features]
y = combined['Target']

print(f"Total rows for tuning: {len(X)}")
print("Starting GridSearch — this may take 20-40 minutes...")
print()

# --- PARAMETER GRID ---
param_grid = {
    'n_estimators'     : [200, 300, 500],
    'learning_rate'    : [0.01, 0.05, 0.1],
    'max_depth'        : [3, 4, 6],
    'subsample'        : [0.7, 0.8, 1.0],
    'colsample_bytree' : [0.7, 0.8, 1.0],
}

# TimeSeriesSplit respects time order — no future leakage
tscv = TimeSeriesSplit(n_splits=5)

base_model = XGBClassifier(
    eval_metric  = 'logloss',
    random_state = 42
)

grid_search = GridSearchCV(
    estimator  = base_model,
    param_grid = param_grid,
    cv         = tscv,
    scoring    = 'accuracy',
    n_jobs     = -1,        # use all CPU cores
    verbose    = 1          # show progress
)

grid_search.fit(X, y)

# --- RESULTS ---
print()
print("=" * 55)
print("✅ GridSearch Complete!")
print(f"📊 Best CV Accuracy  : {grid_search.best_score_*100:.2f}%")
print(f"🏆 Best Parameters   :")
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")
print("=" * 55)

# --- TRAIN FINAL MODEL WITH BEST PARAMS ---
best_params = grid_search.best_params_

# Compute class balance ratio
down_count = int((y == 0).sum())
up_count   = int((y == 1).sum())
ratio      = down_count / up_count
print(f"\n⚖️  Class ratio (DOWN/UP): {ratio:.3f}")

final_model = XGBClassifier(
    **best_params,
    scale_pos_weight = ratio,
    eval_metric      = 'logloss',
    random_state     = 42
)

# Train on 80%, test on last 20%
split   = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

final_model.fit(X_train, y_train)
preds    = final_model.predict(X_test)
accuracy = accuracy_score(y_test, preds)

print(f"\n📊 Final Model Accuracy (best params): {accuracy*100:.2f}%")

# --- FEATURE IMPORTANCE ---
print("\n🔍 Feature importance (tuned XGBoost):")
importances = sorted(zip(features, final_model.feature_importances_), key=lambda x: -x[1])
for feat, imp in importances:
    print(f"   {feat}: {imp*100:.1f}%")

# --- SAVE ---
with open("xgboost_tuned_model.pkl", "wb") as f:
    pickle.dump(final_model, f)

print("\n💾 Tuned model saved to xgboost_tuned_model.pkl")