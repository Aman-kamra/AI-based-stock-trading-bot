import pandas as pd
import numpy as np
import pickle
import time

# Load model
with open("xgboost_tuned_model.pkl", "rb") as f:
    model = pickle.load(f)

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

features = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change'
]

INITIAL_CAPITAL = 10000
COMMISSION_RATE = 0.001
SLIPPAGE = 0.001

stop_loss_options       = [0.03, 0.05, 0.07, 0.10]
take_profit_options     = [0.05, 0.10, 0.15, 0.20]
position_sizes          = [500, 1000, 2000]
confidence_thresholds   = [0.50, 0.52, 0.55, 0.60]

total_combos = (len(stop_loss_options) * len(take_profit_options)
                 * len(position_sizes) * len(confidence_thresholds))

print("="*70)
print("PARAMETER OPTIMIZATION BACKTEST")
print("="*70)
print(f"Total combinations to test: {total_combos}")
print("="*70 + "\n")

# ── LOAD ALL DATA FIRST (convert to numpy for speed) ──────────────
print("Loading data and computing predictions...")
all_data = {}
for ticker in tickers:
    df = pd.read_csv(f"{ticker}_features.csv", index_col="Date", parse_dates=True)
    df.dropna(inplace=True)
    X = df[features]
    probs = model.predict_proba(X)[:, 1]

    # Pre-extract as numpy arrays — MUCH faster than iterrows in the loop
    close = df['Close'].values
    all_data[ticker] = {
        'probs': probs[:-1],          # prediction at day i
        'entry': close[:-1],          # entry price at day i
        'next_close': close[1:],      # next day close
    }
    print(f"  {ticker}: {len(probs)} rows loaded")

print("\nStarting optimization...\n")

best_result  = None
best_return  = -float('inf')
all_results  = []

start_time = time.time()
combo_num  = 0

for stop_loss in stop_loss_options:
    for take_profit in take_profit_options:
        for pos_size in position_sizes:
            for confidence in confidence_thresholds:
                combo_num += 1

                total_pnl    = 0.0
                total_trades = 0
                wins         = 0

                for ticker in tickers:
                    d           = all_data[ticker]
                    probs       = d['probs']
                    entry       = d['entry']
                    next_close  = d['next_close']

                    # Vectorized — only take BUY signals above confidence
                    mask = probs >= confidence
                    if not mask.any():
                        continue

                    e  = entry[mask]
                    nc = next_close[mask]

                    entry_ws    = e * (1 + SLIPPAGE)
                    stop_price  = entry_ws * (1 - stop_loss)
                    profit_price= entry_ws * (1 + take_profit)

                    exit_price = nc * (1 - SLIPPAGE)
                    exit_price = np.where(nc < stop_price, stop_price, exit_price)
                    exit_price = np.where(nc > profit_price, profit_price, exit_price)

                    pnl = (exit_price - entry_ws) * (pos_size / entry_ws)
                    commission = pos_size * COMMISSION_RATE
                    pnl -= commission

                    total_pnl    += pnl.sum()
                    total_trades += len(pnl)
                    wins         += (pnl > 0).sum()

                win_rate     = (wins / total_trades * 100) if total_trades > 0 else 0
                total_return = (total_pnl / INITIAL_CAPITAL * 100) if INITIAL_CAPITAL > 0 else 0

                result = {
                    'Stop_Loss': f"{stop_loss*100:.0f}%",
                    'Take_Profit': f"{take_profit*100:.0f}%",
                    'Position_Size': pos_size,
                    'Confidence': f"{confidence*100:.0f}%",
                    'Trades': total_trades,
                    'Win_Rate': win_rate,
                    'Total_PnL': total_pnl,
                    'Return_%': total_return
                }
                all_results.append(result)

                if total_pnl > best_return:
                    best_return = total_pnl
                    best_result = result

                # ── PROGRESS UPDATE ──────────────────────────
                elapsed   = time.time() - start_time
                avg_time  = elapsed / combo_num
                remaining = avg_time * (total_combos - combo_num)
                pct       = combo_num / total_combos * 100

                print(f"[{combo_num:3d}/{total_combos}] {pct:5.1f}% | "
                      f"SL={stop_loss*100:.0f}% TP={take_profit*100:.0f}% "
                      f"Pos=${pos_size} Conf={confidence*100:.0f}% | "
                      f"PnL=${total_pnl:8,.0f} | "
                      f"Elapsed={elapsed:5.1f}s | ETA={remaining:5.1f}s", end='\r')

                if combo_num % 20 == 0 or combo_num == total_combos:
                    print()  # newline every 20 to keep some history visible

print("\n\n" + "="*70)
print(f"✅ Done! Tested {combo_num} combinations in {time.time()-start_time:.1f}s")
print("="*70)

results_df = pd.DataFrame(all_results)
results_df = results_df.sort_values('Total_PnL', ascending=False)

print("\nTOP 10 BEST PARAMETER COMBINATIONS:")
print("="*70)
print(results_df.head(10).to_string(index=False))

print("\n" + "="*70)
print("BEST RESULT:")
print("="*70)
print(f"Stop Loss:       {best_result['Stop_Loss']}")
print(f"Take Profit:     {best_result['Take_Profit']}")
print(f"Position Size:   ${best_result['Position_Size']}")
print(f"Confidence:      {best_result['Confidence']}")
print(f"Total Trades:    {best_result['Trades']}")
print(f"Win Rate:        {best_result['Win_Rate']:.1f}%")
print(f"Total P&L:       ${best_result['Total_PnL']:,.0f}")
print(f"Return:          {best_result['Return_%']:+.2f}%")

if best_result['Total_PnL'] > 0:
    print(f"\n✅ PROFITABLE! Gained ${best_result['Total_PnL']:,.0f}")
else:
    print(f"\n❌ LOSS! Lost ${abs(best_result['Total_PnL']):,.0f}")

results_df.to_csv("backtest_optimization_results.csv", index=False)
print("\nSaved backtest_optimization_results.csv")