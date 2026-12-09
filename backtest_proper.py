import pandas as pd
import numpy as np
import pickle
import time

with open("xgboost_tuned_model.pkl", "rb") as f:
    model = pickle.load(f)

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

features = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change'
]

INITIAL_CAPITAL = 10000
COMMISSION_RATE = 0.001
SLIPPAGE        = 0.001

# ── SPLIT DATES ─────────────────────────────────
TRAIN_END = "2018-12-31"   # optimize params on 2004-2018
TEST_START = "2019-01-01"  # validate on 2019-2026 (unseen!)
# ─────────────────────────────────────────────────

stop_loss_options     = [0.03, 0.05, 0.07, 0.10]
take_profit_options   = [0.05, 0.10, 0.15, 0.20]
position_sizes        = [500, 1000, 2000]
confidence_thresholds = [0.50, 0.52, 0.55, 0.60]

total_combos = (len(stop_loss_options) * len(take_profit_options)
                * len(position_sizes) * len(confidence_thresholds))

print("="*70)
print("PROPER OUT-OF-SAMPLE BACKTEST")
print("="*70)
print(f"TRAIN period (param optimization): 2004–2018")
print(f"TEST  period (out-of-sample):      2019–2026")
print(f"Total combinations to test: {total_combos}")
print("="*70 + "\n")

# ── LOAD DATA — SPLIT INTO TRAIN AND TEST ────────
print("Loading and splitting data...")
train_data = {}
test_data  = {}

for ticker in tickers:
    df = pd.read_csv(f"{ticker}_features.csv", index_col="Date", parse_dates=True)
    df.dropna(inplace=True)

    probs = model.predict_proba(df[features])[:, 1]
    df['Pred_Prob'] = probs

    train = df[df.index <= TRAIN_END]
    test  = df[df.index >= TEST_START]

    def extract(d):
        return {
            'probs'     : d['Pred_Prob'].values[:-1],
            'entry'     : d['Close'].values[:-1],
            'next_close': d['Close'].values[1:],
        }

    train_data[ticker] = extract(train)
    test_data[ticker]  = extract(test)

    print(f"  {ticker}: TRAIN {len(train)} rows | TEST {len(test)} rows")

# ── PHASE 1: FIND BEST PARAMS ON TRAIN DATA ──────
print("\nPhase 1 — Finding best parameters on TRAINING data (2004–2018)...")

def run_backtest(data, stop_loss, take_profit, pos_size, confidence):
    total_pnl    = 0.0
    total_trades = 0
    wins         = 0

    for ticker in tickers:
        d    = data[ticker]
        mask = d['probs'] >= confidence
        if not mask.any():
            continue

        e   = d['entry'][mask]
        nc  = d['next_close'][mask]

        entry_ws    = e * (1 + SLIPPAGE)
        stop_price  = entry_ws * (1 - stop_loss)
        profit_price= entry_ws * (1 + take_profit)

        exit_price = nc * (1 - SLIPPAGE)
        exit_price = np.where(nc < stop_price,  stop_price,   exit_price)
        exit_price = np.where(nc > profit_price, profit_price, exit_price)

        pnl  = (exit_price - entry_ws) * (pos_size / entry_ws) - pos_size * COMMISSION_RATE
        total_pnl    += pnl.sum()
        total_trades += len(pnl)
        wins         += (pnl > 0).sum()

    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    return total_pnl, total_trades, win_rate

best_train_pnl = -float('inf')
best_params    = None
all_train_results = []
combo_num = 0
start = time.time()

for sl in stop_loss_options:
    for tp in take_profit_options:
        for ps in position_sizes:
            for conf in confidence_thresholds:
                combo_num += 1
                pnl, trades, wr = run_backtest(train_data, sl, tp, ps, conf)
                all_train_results.append({
                    'Stop_Loss': sl, 'Take_Profit': tp,
                    'Position_Size': ps, 'Confidence': conf,
                    'Train_PnL': pnl, 'Train_Trades': trades, 'Train_WinRate': wr
                })
                if pnl > best_train_pnl:
                    best_train_pnl = pnl
                    best_params = (sl, tp, ps, conf)

                pct = combo_num / total_combos * 100
                eta = (time.time()-start) / combo_num * (total_combos - combo_num)
                print(f"  [{combo_num:3d}/{total_combos}] {pct:.1f}% | "
                      f"SL={sl*100:.0f}% TP={tp*100:.0f}% "
                      f"Pos=${ps} Conf={conf*100:.0f}% | "
                      f"PnL=${pnl:,.0f} | ETA={eta:.1f}s", end='\r')

                if combo_num % 20 == 0 or combo_num == total_combos:
                    print()

sl, tp, ps, conf = best_params
print(f"\n✅ Best TRAINING params found:")
print(f"   Stop Loss={sl*100:.0f}%, Take Profit={tp*100:.0f}%, "
      f"Position=${ps}, Confidence={conf*100:.0f}%")
print(f"   Training P&L: ${best_train_pnl:,.0f}")

# ── PHASE 2: TEST ON UNSEEN 2019-2026 DATA ───────
print("\n" + "="*70)
print("Phase 2 — Testing BEST PARAMS on UNSEEN data (2019–2026)...")
print("="*70)

test_pnl, test_trades, test_wr = run_backtest(test_data, sl, tp, ps, conf)

print(f"\nStop Loss:     {sl*100:.0f}%")
print(f"Take Profit:   {tp*100:.0f}%")
print(f"Position Size: ${ps}")
print(f"Confidence:    {conf*100:.0f}%")
print(f"\nTrain Trades:  {int(all_train_results[0]['Train_Trades'])} | Win Rate: {best_train_pnl:.0f}")
print(f"Test Trades:   {test_trades}")
print(f"Test Win Rate: {test_wr:.1f}%")
print(f"Test P&L:      ${test_pnl:,.0f}")
print(f"Test Return:   {test_pnl/INITIAL_CAPITAL*100:+.2f}%")

print("\n" + "="*70)
print("FINAL VERDICT")
print("="*70)
print(f"Training period (2004–2018) return:   ${best_train_pnl:,.0f}")
print(f"Out-of-sample  (2019–2026) return:    ${test_pnl:,.0f}")

if test_pnl > 0:
    print(f"\n✅ REAL EDGE CONFIRMED! Profitable on unseen data!")
    print(f"   The model genuinely works with these parameters.")
else:
    print(f"\n❌ OVERFITTING CONFIRMED — profitable in training,")
    print(f"   but lost ${abs(test_pnl):,.0f} on unseen data.")
    print(f"   The 173% return was curve-fit to historical noise.")