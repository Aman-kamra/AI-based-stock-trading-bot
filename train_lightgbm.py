import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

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

# --- TRAIN LIGHTGBM ---
model = LGBMClassifier(
    n_estimators      = 200,
    learning_rate     = 0.01,
    max_depth         = 3,
    subsample         = 0.7,
    colsample_bytree  = 0.7,
    scale_pos_weight  = ratio,
    random_state      = 42,
    verbose           = -1       # suppress training logs
)
model.fit(X_train, y_train)

# --- EVALUATE ---
predictions = model.predict(X_test)
accuracy    = accuracy_score(y_test, predictions)

print(f"\n✅ LightGBM Model Trained! (5 stocks combined)")
print(f"📊 Accuracy: {accuracy * 100:.2f}%")
print()
print("📋 Detailed Report:")
print(classification_report(y_test, predictions, target_names=['DOWN', 'UP']))

# --- FEATURE IMPORTANCE ---
print("🔍 Feature importance (LightGBM):")
importances = sorted(zip(features, model.feature_importances_), key=lambda x: -x[1])
for feat, imp in importances:
    print(f"   {feat}: {imp:.0f} (raw score)")

# --- PER STOCK ACCURACY ---
print("\n📈 Accuracy breakdown by stock:")
for ticker in tickers:
    mask  = test_df['Ticker'] == ticker
    t_acc = accuracy_score(y_test[mask], model.predict(X_test[mask]))
    print(f"   {ticker}: {t_acc*100:.2f}%")

# --- COMPARE ALL MODELS SO FAR ---
print("\n📊 Model Comparison:")
print(f"   Random Forest (combined)  : 51.77%")
print(f"   XGBoost tuned (combined)  : 52.48%")
print(f"   LightGBM      (combined)  : {accuracy*100:.2f}%")

# --- SAVE ---
with open("lightgbm_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n💾 Model saved to lightgbm_model.pkl")