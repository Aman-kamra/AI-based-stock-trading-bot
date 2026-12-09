import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

features = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change'
]

all_train = []
all_test  = []

for ticker in tickers:
    df = pd.read_csv(f"{ticker}_features.csv", index_col="Date")
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df.dropna(inplace=True)
    df['Ticker'] = ticker

    split = int(len(df) * 0.8)
    all_train.append(df.iloc[:split])
    all_test.append(df.iloc[split:])

train_df = pd.concat(all_train)
test_df  = pd.concat(all_test)

X_train = train_df[features]
y_train = train_df['Target']
X_test  = test_df[features]
y_test  = test_df['Target']

down_count = int((y_train == 0).sum())
up_count   = int((y_train == 1).sum())
ratio      = down_count / up_count
print(f"⚖️  Class ratio: {ratio:.3f}")
print(f"Training rows : {len(X_train)}")
print(f"Testing rows  : {len(X_test)}")
print()

# --- DEFINE 3 MODELS ---
rf = RandomForestClassifier(
    n_estimators = 200,
    max_depth    = 10,
    random_state = 42
)

xgb = XGBClassifier(
    n_estimators      = 200,
    learning_rate     = 0.01,
    max_depth         = 3,
    subsample         = 0.7,
    colsample_bytree  = 0.7,
    scale_pos_weight  = ratio,
    eval_metric       = 'logloss',
    random_state      = 42
)

lgbm = LGBMClassifier(
    n_estimators     = 200,
    learning_rate    = 0.01,
    max_depth        = 3,
    subsample        = 0.7,
    colsample_bytree = 0.7,
    scale_pos_weight = ratio,
    random_state     = 42,
    verbose          = -1
)

# --- SOFT VOTING ENSEMBLE ---
# soft = uses probability scores, not just hard votes
# weights = XGBoost gets more say since it performed best solo
ensemble = VotingClassifier(
    estimators = [
        ('rf',   rf),
        ('xgb',  xgb),
        ('lgbm', lgbm)
    ],
    voting  = 'soft',
    weights = [1, 2, 1]   # XGBoost gets double weight
)

print("Training ensemble (RF + XGBoost + LightGBM)...")
ensemble.fit(X_train, y_train)
print("Done!\n")

# --- EVALUATE ENSEMBLE ---
predictions = ensemble.predict(X_test)
accuracy    = accuracy_score(y_test, predictions)

print(f"✅ Voting Ensemble Complete!")
print(f"📊 Ensemble Accuracy: {accuracy * 100:.2f}%")
print()
print("📋 Detailed Report:")
print(classification_report(y_test, predictions, target_names=['DOWN', 'UP']))

# --- PER STOCK ---
print("📈 Accuracy breakdown by stock:")
for ticker in tickers:
    mask  = test_df['Ticker'] == ticker
    t_acc = accuracy_score(y_test[mask], ensemble.predict(X_test[mask]))
    print(f"   {ticker}: {t_acc*100:.2f}%")

# --- FINAL COMPARISON ---
print("\n📊 Final Model Comparison:")
print(f"   Random Forest solo       : 51.77%")
print(f"   XGBoost tuned solo       : 52.48%")
print(f"   LightGBM solo            : 50.06%")
print(f"   Voting Ensemble (RF+XGB+LGBM) : {accuracy*100:.2f}%")
winner = max([("Random Forest", 51.77), ("XGBoost", 52.48), ("LightGBM", 50.06), ("Ensemble", accuracy*100)], key=lambda x: x[1])
print(f"\n🏆 Best Model: {winner[0]} at {winner[1]:.2f}%")

# --- SAVE ---
with open("ensemble_model.pkl", "wb") as f:
    pickle.dump(ensemble, f)

print("\n💾 Ensemble saved to ensemble_model.pkl")