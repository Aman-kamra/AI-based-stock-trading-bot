import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import pickle

# Load the best trained model
with open("xgboost_tuned_model.pkl", "rb") as f:
    model = pickle.load(f)

tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

features = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change'
]

# ── BACKTEST PARAMETERS ──────────────────────────
INITIAL_CAPITAL     = 10000      # Start with $10k
POSITION_SIZE       = 1000       # Trade $1k per stock
COMMISSION_RATE     = 0.001      # 0.1% commission per trade
SLIPPAGE            = 0.001      # 0.1% slippage (avg spread)
STOP_LOSS_PCT       = 0.05       # 5% stop loss
TAKE_PROFIT_PCT     = 0.10       # 10% take profit
# ─────────────────────────────────────────────────

print("="*60)
print("BACKTEST: XGBoost 52.48% Model")
print("="*60)
print(f"Initial capital: ${INITIAL_CAPITAL:,.0f}")
print(f"Position size per trade: ${POSITION_SIZE:,.0f}")
print(f"Commission: {COMMISSION_RATE*100:.2f}%")
print(f"Slippage: {SLIPPAGE*100:.2f}%")
print(f"Stop loss: {STOP_LOSS_PCT*100:.1f}%")
print(f"Take profit: {TAKE_PROFIT_PCT*100:.1f}%")
print()

# ── RUN BACKTEST ──────────────────────────────
results = []
capital = INITIAL_CAPITAL

for ticker in tickers:
    print(f"Backtesting {ticker}...")

    # Load price data
    df = pd.read_csv(f"{ticker}_features.csv", index_col="Date", parse_dates=True)
    df.dropna(inplace=True)

    # Calculate predictions
    X = df[features]
    probs = model.predict_proba(X)[:, 1]  # Probability of UP
    df['Pred_Prob'] = probs
    df['Pred'] = (probs > 0.5).astype(int)  # 1=UP, 0=DOWN

    # Simulate trades
    trades = 0
    wins = 0
    losses = 0
    total_pnl = 0

    for i in range(len(df) - 1):
        pred = df.iloc[i]['Pred']
        entry_price = df.iloc[i]['Close']
        next_close = df.iloc[i+1]['Close']

        if pred == 1:  # BUY signal
            # Entry
            entry_with_slippage = entry_price * (1 + SLIPPAGE)
            commission = POSITION_SIZE * COMMISSION_RATE
            capital -= commission

            # Exit (next day close or stop/profit)
            stop_price = entry_with_slippage * (1 - STOP_LOSS_PCT)
            profit_price = entry_with_slippage * (1 + TAKE_PROFIT_PCT)

            # Use next day's close (simplified: assume we can exit at close)
            exit_price = next_close * (1 - SLIPPAGE)

            # Check if hit stop or profit
            if next_close < stop_price:
                exit_price = stop_price
            elif next_close > profit_price:
                exit_price = profit_price

            pnl = (exit_price - entry_with_slippage) * (POSITION_SIZE / entry_with_slippage)
            commission = POSITION_SIZE * COMMISSION_RATE
            pnl -= commission

            capital += pnl
            total_pnl += pnl
            trades += 1

            if pnl > 0:
                wins += 1
            else:
                losses += 1

    win_rate = (wins / trades * 100) if trades > 0 else 0
    avg_win = (total_pnl / trades) if trades > 0 else 0

    results.append({
        'Ticker': ticker,
        'Trades': trades,
        'Wins': wins,
        'Losses': losses,
        'Win Rate': win_rate,
        'Total PnL': total_pnl,
        'Avg PnL/Trade': avg_win
    })

    print(f"  Trades: {trades} | Wins: {wins} ({win_rate:.1f}%) | Total PnL: ${total_pnl:,.0f}")

# ── SUMMARY ────────────────────────────────────
print("\n" + "="*60)
print("BACKTEST RESULTS")
print("="*60)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

print(f"\n💰 FINAL CAPITAL: ${capital:,.0f}")
print(f"📊 Total Return: {(capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100:+.2f}%")

total_trades = results_df['Trades'].sum()
total_wins = results_df['Wins'].sum()
total_losses = results_df['Losses'].sum()
total_pnl = results_df['Total PnL'].sum()

print(f"\n📈 Overall Statistics:")
print(f"   Total Trades: {total_trades}")
print(f"   Win Rate: {total_wins / total_trades * 100:.1f}%")
print(f"   Total P&L: ${total_pnl:,.0f}")
print(f"   Avg P&L per Trade: ${total_pnl / total_trades:,.0f}" if total_trades > 0 else "")

if capital > INITIAL_CAPITAL:
    print(f"\n✅ PROFITABLE! Gained ${capital - INITIAL_CAPITAL:,.0f}")
else:
    print(f"\n❌ LOSS! Lost ${INITIAL_CAPITAL - capital:,.0f}")

results_df.to_csv("backtest_results.csv", index=False)
print("\nSaved backtest_results.csv")