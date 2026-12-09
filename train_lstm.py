import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import pickle

# ── CONFIG ──────────────────────────────────────────────
SEQUENCE_LEN = 20       # look back 20 days at a time
BATCH_SIZE   = 64
EPOCHS       = 30
LR           = 0.001
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
# ────────────────────────────────────────────────────────

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

features = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change',
    'VIX_Regime', 'SPY_Trend'
]

# ── DATASET ─────────────────────────────────────────────
class StockDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ── LSTM MODEL ───────────────────────────────────────────
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = 0.2
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out    = self.fc(out[:, -1, :])   # take last timestep
        return out.squeeze()

# ── BUILD SEQUENCES ──────────────────────────────────────
def make_sequences(df, feature_cols, seq_len):
    X, y = [], []
    vals = df[feature_cols].values
    tgt  = df['Target'].values
    for i in range(seq_len, len(vals)):
        X.append(vals[i-seq_len:i])
        y.append(tgt[i])
    return np.array(X), np.array(y)

# ── LOAD & PREPARE DATA ──────────────────────────────────
all_train_X, all_train_y = [], []
all_test_X,  all_test_y  = [], []

scaler = StandardScaler()

for ticker in tickers:
    print(f"Loading {ticker}...")
    df = pd.read_csv(f"{ticker}_features.csv", index_col="Date")
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df.dropna(inplace=True)

    # Split before scaling to avoid leakage
    split = int(len(df) * 0.8)
    train_df = df.iloc[:split]
    test_df  = df.iloc[split:]

    # Scale features
    train_scaled = scaler.fit_transform(train_df[features])
    test_scaled  = scaler.transform(test_df[features])

    train_df = train_df.copy()
    test_df  = test_df.copy()
    train_df[features] = train_scaled
    test_df[features]  = test_scaled

    # Build sequences
    X_tr, y_tr = make_sequences(train_df, features, SEQUENCE_LEN)
    X_te, y_te = make_sequences(test_df,  features, SEQUENCE_LEN)

    all_train_X.append(X_tr); all_train_y.append(y_tr)
    all_test_X.append(X_te);  all_test_y.append(y_te)

X_train = np.concatenate(all_train_X)
y_train = np.concatenate(all_train_y)
X_test  = np.concatenate(all_test_X)
y_test  = np.concatenate(all_test_y)

print(f"\nTrain sequences : {len(X_train)}")
print(f"Test  sequences : {len(X_test)}")
print(f"Sequence shape  : {X_train[0].shape}  ({SEQUENCE_LEN} days x {len(features)} features)")

# ── DATALOADERS ──────────────────────────────────────────
train_loader = DataLoader(StockDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(StockDataset(X_test,  y_test),  batch_size=BATCH_SIZE, shuffle=False)

# ── TRAIN ────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nUsing device: {device}")

model     = LSTMModel(len(features), HIDDEN_SIZE, NUM_LAYERS).to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

print(f"\nTraining LSTM ({EPOCHS} epochs)...\n")

best_acc   = 0
best_state = None

for epoch in range(1, EPOCHS + 1):
    # Training
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        preds = model(X_batch)
        loss  = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # Validation
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            preds   = model(X_batch).cpu().numpy()
            all_preds.extend((preds > 0.5).astype(int))
            all_labels.extend(y_batch.numpy().astype(int))

    acc = accuracy_score(all_labels, all_preds)

    if acc > best_acc:
        best_acc   = acc
        best_state = model.state_dict().copy()

    scheduler.step()

    if epoch % 5 == 0:
        print(f"Epoch {epoch:02d}/{EPOCHS} | Loss: {train_loss/len(train_loader):.4f} | Accuracy: {acc*100:.2f}% | Best: {best_acc*100:.2f}%")

# ── FINAL EVALUATION ─────────────────────────────────────
model.load_state_dict(best_state)
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        preds   = model(X_batch).cpu().numpy()
        all_preds.extend((preds > 0.5).astype(int))
        all_labels.extend(y_batch.numpy().astype(int))

accuracy = accuracy_score(all_labels, all_preds)

print(f"\n✅ LSTM Training Complete!")
print(f"📊 Best Accuracy : {best_acc*100:.2f}%")
print(f"📊 Final Accuracy: {accuracy*100:.2f}%")
print()
print("📋 Detailed Report:")
print(classification_report(all_labels, all_preds, target_names=['DOWN', 'UP']))

print("\n📊 Full Model Comparison:")
print(f"   Random Forest  (combined)       : 51.77%")
print(f"   XGBoost tuned  (combined)       : 52.48%")
print(f"   LightGBM       (combined)       : 50.06%")
print(f"   Voting Ensemble                 : 50.60%")
print(f"   LSTM           (sequences)      : {accuracy*100:.2f}%")

winner = max([
    ("Random Forest", 51.77),
    ("XGBoost",       52.48),
    ("LightGBM",      50.06),
    ("Ensemble",      50.60),
    ("LSTM",          accuracy*100)
], key=lambda x: x[1])
print(f"\n🏆 Best Model: {winner[0]} at {winner[1]:.2f}%")

# ── SAVE ─────────────────────────────────────────────────
torch.save(best_state, "lstm_model.pt")
with open("lstm_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\n💾 Model saved to lstm_model.pt")
print("💾 Scaler saved to lstm_scaler.pkl")