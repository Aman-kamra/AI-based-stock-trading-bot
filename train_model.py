import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

features = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change'
]

all_train = []
all_test = []

# --- LOAD EACH STOCK, SPLIT INDIVIDUALLY, THEN COMBINE ---
# (splitting per-stock first avoids mixing future/past across the dataset)
for ticker in tickers:
    df = pd.read_csv(f"{ticker}_features.csv", index_col="Date")
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df.dropna(inplace=True)
    df['Ticker'] = ticker

    split_point = int(len(df) * 0.8)
    train_part = df.iloc[:split_point]
    test_part = df.iloc[split_point:]

    all_train.append(train_part)
    all_test.append(test_part)
    print(f"{ticker}: {len(train_part)} train rows, {len(test_part)} test rows")

# --- COMBINE ALL STOCKS ---
train_df = pd.concat(all_train)
test_df = pd.concat(all_test)

X_train = train_df[features]
y_train = train_df['Target']
X_test = test_df[features]
y_test = test_df['Target']

print(f"\nTotal training rows: {len(X_train)}")
print(f"Total testing rows: {len(X_test)}")

# --- TRAIN MODEL ---
model = RandomForestClassifier(n_estimators=300, random_state=42, max_depth=10)
model.fit(X_train, y_train)

# --- TEST MODEL ---
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\n✅ Combined Model Trained Successfully! (5 stocks)")
print(f"📊 Accuracy: {accuracy * 100:.2f}%")
print()
print("📋 Detailed Report:")
print(classification_report(y_test, predictions, target_names=['DOWN', 'UP']))

# --- FEATURE IMPORTANCE ---
print("🔍 Which features matter most:")
importances = sorted(zip(features, model.feature_importances_), key=lambda x: -x[1])
for feat, imp in importances:
    print(f"   {feat}: {imp*100:.1f}%")

# --- ACCURACY PER STOCK (bonus insight) ---
print("\n📈 Accuracy breakdown by stock:")
for ticker in tickers:
    mask = test_df['Ticker'] == ticker
    t_acc = accuracy_score(y_test[mask], model.predict(X_test[mask]))
    print(f"   {ticker}: {t_acc*100:.2f}%")

# --- SAVE MODEL ---
with open("combined_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n💾 Model saved to combined_model.pkl")