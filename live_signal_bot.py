import yfinance as yf
import pandas as pd
import numpy as np
import pickle
from datetime import datetime

# Load best model
with open("xgboost_tuned_model.pkl", "rb") as f:
    model = pickle.load(f)

FEATURES = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change'
]

# Confirmed profitable parameters
CONFIDENCE_THRESHOLD = 0.52
STOP_LOSS_PCT        = 0.03
TAKE_PROFIT_PCT      = 0.20
POSITION_SIZE        = 2000

def compute_features(df):
    df = df.copy()
    df['SMA20']             = df['Close'].rolling(20).mean()
    df['Price_SMA20_Ratio'] = df['Close'] / df['SMA20']
    df['Momentum_10']       = df['Close'].pct_change(10)
    delta                   = df['Close'].diff()
    gain                    = delta.clip(lower=0).rolling(14).mean()
    loss                    = (-delta.clip(upper=0)).rolling(14).mean()
    df['RSI']               = 100 - (100 / (1 + gain / loss))
    ema12                   = df['Close'].ewm(span=12).mean()
    ema26                   = df['Close'].ewm(span=26).mean()
    macd                    = ema12 - ema26
    signal                  = macd.ewm(span=9).mean()
    df['MACD_Diff']         = macd - signal
    df['Volatility_10']     = df['Close'].pct_change().rolling(10).std()
    df['Daily_Range']       = (df['High'] - df['Low']) / df['Close']
    df['Volume_SMA20']      = df['Volume'].rolling(20).mean()
    df['Volume_Spike']      = df['Volume'] / df['Volume_SMA20']
    df['Price_Change']      = df['Close'].pct_change()
    return df.dropna()

def get_signal(ticker):
    ticker = ticker.upper().strip()
    try:
        raw = yf.download(ticker, period="60d", interval="1d", progress=False, auto_adjust=True)

        if raw.empty or len(raw) < 30:
            return None, f"❌ '{ticker}' not found or not enough data. Check the ticker symbol."

        raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
        raw = raw[['Close','High','Low','Open','Volume']].copy()

        df = compute_features(raw)
        if df.empty:
            return None, "❌ Could not compute features."

        latest   = df.iloc[-1]
        X        = latest[FEATURES].values.reshape(1, -1)
        prob_up  = model.predict_proba(X)[0][1]
        price    = float(latest['Close'])

        # Get company name
        info = yf.Ticker(ticker).fast_info
        try:
            name = yf.Ticker(ticker).info.get('shortName', ticker)
        except:
            name = ticker

        return {
            'ticker'   : ticker,
            'name'     : name,
            'price'    : price,
            'prob_up'  : prob_up,
            'prob_down': 1 - prob_up,
        }, None

    except Exception as e:
        return None, f"❌ Error fetching {ticker}: {e}"

def print_signal(data):
    ticker   = data['ticker']
    name     = data['name']
    price    = data['price']
    prob_up  = data['prob_up']
    prob_down= data['prob_down']

    stop  = price * (1 - STOP_LOSS_PCT)
    tp    = price * (1 + TAKE_PROFIT_PCT)
    risk  = POSITION_SIZE * STOP_LOSS_PCT
    reward= POSITION_SIZE * TAKE_PROFIT_PCT

    print(f"\n{'='*55}")
    print(f"  {ticker}  —  {name}")
    print(f"{'='*55}")
    print(f"  Current Price : ${price:.2f}")
    print(f"  Prob UP       : {prob_up*100:.1f}%")
    print(f"  Prob DOWN     : {prob_down*100:.1f}%")
    print()

    if prob_up >= CONFIDENCE_THRESHOLD:
        print(f"  Signal        : 🟢 BUY")
        print(f"  Entry         : ${price:.2f}")
        print(f"  Stop Loss     : ${stop:.2f}  (max loss  -${risk:.0f})")
        print(f"  Take Profit   : ${tp:.2f}  (max gain +${reward:.0f})")
        print(f"  Risk/Reward   : 1 : {reward/risk:.1f}")
    elif prob_down >= CONFIDENCE_THRESHOLD:
        print(f"  Signal        : 🔴 SELL / AVOID")
        print(f"  Model expects price to drop tomorrow.")
        print(f"  Avoid new long positions today.")
    else:
        print(f"  Signal        : ⚪ HOLD — No clear edge")
        print(f"  Confidence too low to trade (need ≥52%).")
        print(f"  Skip today — wait for stronger signal.")

    print(f"{'='*55}")

# ── MAIN LOOP ────────────────────────────────────
print("="*55)
print("   AI STOCK TRADING BOT — UNIVERSAL SIGNAL BOT")
print(f"   {datetime.now().strftime('%A, %B %d, %Y  %H:%M')}")
print("="*55)
print("  Works for ANY stock on US markets.")
print("  Examples: AAPL, NVDA, META, SPY, AMD, NFLX")
print("  Type 'quit' to exit.")
print()

while True:
    user_input = input("Enter ticker symbol: ").strip()

    if user_input.lower() in ['quit', 'exit', 'q']:
        print("\nBot stopped. Good luck trading!")
        break

    if not user_input:
        continue

    # Allow multiple tickers at once e.g. "AAPL MSFT NVDA"
    tickers = user_input.upper().split()

    for ticker in tickers:
        print(f"  Fetching {ticker}...", end='\r')
        data, error = get_signal(ticker)

        if error:
            print(f"  {error}")
        else:
            print_signal(data)