import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

features = [
    # Original 8 price features
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change',
    # 2 strongest market features
    'VIX_Regime',   # is market fearful (VIX > 20) or calm?
    'SPY_Trend',    # is S&P 500 above its 20-day average?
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
    print(f"{ticker}: {split} train rows, {len(df)-split} test rows")

train_df = pd.concat(all_train)
test_df  = pd.concat(all_test)

X_train = train_df[features]
y_train = train_df['Target']
X_test  = test_df[features]
y_test  = test_df['Target']

print(f"\nTotal training rows : {len(X_train)}")
print(f"Total testing rows  : {len(X_test)}")

# Class balance ratio
down_count = int((y_train == 0).sum())
up_count   = int((y_train == 1).sum())
ratio      = down_count / up_count
print(f"⚖️  Class ratio (DOWN/UP): {ratio:.3f}")

# --- TRAIN XGBOOST (best tuned params + 2 market features) ---
model = XGBClassifier(
    n_estimators      = 200,
    learning_rate     = 0.01,
    max_depth         = 3,
    subsample         = 0.7,
    colsample_bytree  = 0.7,
    scale_pos_weight  = ratio,
    eval_metric       = 'logloss',
    random_state      = 42
)
model.fit(X_train, y_train)

# --- EVALUATE ---
predictions = model.predict(X_test)
accuracy    = accuracy_score(y_test, predictions)

print(f"\n✅ XGBoost Model Trained! (5 stocks + VIX/SPY)")
print(f"📊 Accuracy: {accuracy * 100:.2f}%")
print()
print("📋 Detailed Report:")
print(classification_report(y_test, predictions, target_names=['DOWN', 'UP']))

# --- FEATURE IMPORTANCE ---
print("🔍 Feature importance:")
importances = sorted(zip(features, model.feature_importances_), key=lambda x: -x[1])
for feat, imp in importances:
    print(f"   {feat}: {imp*100:.1f}%")

# --- PER STOCK ACCURACY ---
print("\n📈 Accuracy breakdown by stock:")
for ticker in tickers:
    mask  = test_df['Ticker'] == ticker
    t_acc = accuracy_score(y_test[mask], model.predict(X_test[mask]))
    print(f"   {ticker}: {t_acc*100:.2f}%")

# --- COMPARISON ---
print("\n📊 Model Comparison:")
print(f"   Random Forest (combined)         : 51.77%")
print(f"   XGBoost tuned (8 features)       : 52.48%")
print(f"   XGBoost + VIX/SPY (10 features)  : {accuracy*100:.2f}%")
winner = max([
    ("Random Forest", 51.77),
    ("XGBoost tuned", 52.48),
    ("XGBoost+VIX/SPY", accuracy*100)
], key=lambda x: x[1])
print(f"\n🏆 Best Model: {winner[0]} at {winner[1]:.2f}%")

# --- SAVE ---
with open("xgboost_vix_spy_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n💾 Model saved to xgboost_vix_spy_model.pkl")