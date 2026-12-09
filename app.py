import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import json, os

# ── PAGE CONFIG ─────────────────────────────────
st.set_page_config(
    page_title="AI Trading Bot",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── LOAD MODEL ──────────────────────────────────
@st.cache_resource
def load_model():
    with open("xgboost_tuned_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

FEATURES = [
    'Price_SMA20_Ratio', 'Momentum_10', 'RSI', 'MACD_Diff',
    'Volatility_10', 'Daily_Range', 'Volume_Spike', 'Price_Change'
]
FEATURE_LABELS = [
    'Price vs SMA20', '10-Day Momentum', 'RSI', 'MACD Diff',
    'Volatility', 'Daily Range', 'Volume Spike', 'Price Change'
]

CONFIDENCE_THRESHOLD = 0.52
STOP_LOSS_PCT        = 0.03
TAKE_PROFIT_PCT      = 0.20
POSITION_SIZE        = 2000
DEFAULT_TICKERS      = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]
HISTORY_FILE         = "signal_history.json"

# ── FEATURE COMPUTATION ─────────────────────────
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
    signal_line             = macd.ewm(span=9).mean()
    df['MACD_Diff']         = macd - signal_line
    df['Volatility_10']     = df['Close'].pct_change().rolling(10).std()
    df['Daily_Range']       = (df['High'] - df['Low']) / df['Close']
    df['Volume_SMA20']      = df['Volume'].rolling(20).mean()
    df['Volume_Spike']      = df['Volume'] / df['Volume_SMA20']
    df['Price_Change']      = df['Close'].pct_change()
    return df.dropna()

# ── FETCH DATA & SIGNAL ─────────────────────────
@st.cache_data(ttl=300)
def get_signal(ticker):
    ticker = ticker.upper().strip()
    try:
        raw = yf.download(ticker, period="60d", interval="1d",
                          progress=False, auto_adjust=True)
        if raw.empty or len(raw) < 30:
            return None

        raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
        raw = raw[['Close','High','Low','Open','Volume']].copy()

        df = compute_features(raw)
        if df.empty:
            return None

        latest   = df.iloc[-1]
        X        = latest[FEATURES].values.reshape(1, -1)
        prob_up  = float(model.predict_proba(X)[0][1])
        price    = float(latest['Close'])
        feat_vals= [float(latest[f]) for f in FEATURES]

        try:
            info = yf.Ticker(ticker).info
            name = info.get('shortName', ticker)
            sector = info.get('sector', 'N/A')
        except:
            name = ticker
            sector = 'N/A'

        if prob_up >= CONFIDENCE_THRESHOLD:
            signal = 'BUY'
        elif (1 - prob_up) >= CONFIDENCE_THRESHOLD:
            signal = 'SELL'
        else:
            signal = 'HOLD'

        return {
            'ticker'    : ticker,
            'name'      : name,
            'sector'    : sector,
            'price'     : price,
            'prob_up'   : prob_up,
            'signal'    : signal,
            'feat_vals' : feat_vals,
            'df'        : df,
            'raw'       : raw,
        }
    except:
        return None

# ── SIGNAL HISTORY ──────────────────────────────
def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return []

def save_signal(ticker, signal, price, prob_up):
    history = load_history()
    history.append({
        'date'   : datetime.now().strftime('%Y-%m-%d %H:%M'),
        'ticker' : ticker,
        'signal' : signal,
        'price'  : round(price, 2),
        'prob_up': round(prob_up * 100, 1)
    })
    history = history[-100:]  # keep last 100
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f)

# ── PRICE CHART WITH BUY/SELL MARKERS ───────────
def make_chart(data):
    df  = data['df'].copy()
    raw = data['raw'].copy()

    # Get all predictions on the chart window
    X_all  = df[FEATURES].values
    probs  = model.predict_proba(X_all)[:, 1]
    df['prob_up'] = probs
    df['signal']  = np.where(probs >= CONFIDENCE_THRESHOLD, 'BUY',
                    np.where((1-probs) >= CONFIDENCE_THRESHOLD, 'SELL', 'HOLD'))

    buy_df  = df[df['signal'] == 'BUY']
    sell_df = df[df['signal'] == 'SELL']

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.6, 0.2, 0.2],
                        vertical_spacing=0.03)

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=raw.index, open=raw['Open'], high=raw['High'],
        low=raw['Low'], close=raw['Close'],
        name='Price', increasing_line_color='#26a69a',
        decreasing_line_color='#ef5350'
    ), row=1, col=1)

    # SMA20
    fig.add_trace(go.Scatter(
        x=df.index, y=df['SMA20'], name='SMA20',
        line=dict(color='#FFA500', width=1.5, dash='dot')
    ), row=1, col=1)

    # BUY markers
    if not buy_df.empty:
        fig.add_trace(go.Scatter(
            x=buy_df.index, y=buy_df['Close'] * 0.985,
            mode='markers', name='BUY Signal',
            marker=dict(symbol='triangle-up', size=12, color='#00E676')
        ), row=1, col=1)

    # SELL markers
    if not sell_df.empty:
        fig.add_trace(go.Scatter(
            x=sell_df.index, y=sell_df['Close'] * 1.015,
            mode='markers', name='SELL Signal',
            marker=dict(symbol='triangle-down', size=12, color='#FF1744')
        ), row=1, col=1)

    # Volume
    colors = ['#26a69a' if c >= o else '#ef5350'
              for c, o in zip(raw['Close'], raw['Open'])]
    fig.add_trace(go.Bar(
        x=raw.index, y=raw['Volume'], name='Volume',
        marker_color=colors, opacity=0.7
    ), row=2, col=1)

    # RSI
    fig.add_trace(go.Scatter(
        x=df.index, y=df['RSI'], name='RSI',
        line=dict(color='#BA68C8', width=1.5)
    ), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red",   opacity=0.5, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=3, col=1)

    fig.update_layout(
        template='plotly_dark',
        height=550,
        showlegend=True,
        xaxis_rangeslider_visible=False,
        margin=dict(l=0, r=0, t=30, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume",   row=2, col=1)
    fig.update_yaxes(title_text="RSI",      row=3, col=1)
    return fig

# ── FEATURE IMPORTANCE CHART ────────────────────
def make_feature_chart(feat_vals):
    importances = model.feature_importances_
    fig = go.Figure(go.Bar(
        x=importances * 100,
        y=FEATURE_LABELS,
        orientation='h',
        marker=dict(
            color=importances * 100,
            colorscale='Blues',
            showscale=False
        )
    ))
    fig.update_layout(
        template='plotly_dark',
        height=300,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis_title="Importance (%)"
    )
    return fig

# ════════════════════════════════════════════════
# UI LAYOUT
# ════════════════════════════════════════════════

# SIDEBAR
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/stock-market.png", width=60)
    st.title("AI Trading Bot")
    st.caption("XGBoost · 52.48% accuracy · +88.72% backtest return")
    st.divider()

    st.subheader("⚙️ Strategy Parameters")
    st.metric("Stop Loss",    "3%")
    st.metric("Take Profit",  "20%")
    st.metric("Min Confidence", "52%")
    st.metric("Position Size", "$2,000")
    st.divider()

    st.subheader("📋 Navigation")
    page = st.radio("", [
        "📊 Dashboard",
        "🔍 Any Stock Lookup",
        "📜 Signal History"
    ], label_visibility="collapsed")

    st.divider()
    st.caption("⚠️ For educational purposes only. Not financial advice.")

# ── PAGE 1: DASHBOARD ────────────────────────────
if page == "📊 Dashboard":
    st.title("📊 Market Dashboard")
    st.caption(f"Last updated: {datetime.now().strftime('%A, %B %d, %Y  %H:%M')}")

    if st.button("🔄 Refresh All Signals", type="primary"):
        st.cache_data.clear()

    st.divider()

    # Load all 5 default stocks
    results = []
    with st.spinner("Fetching live market data..."):
        for ticker in DEFAULT_TICKERS:
            data = get_signal(ticker)
            if data:
                results.append(data)

    if not results:
        st.error("Could not fetch market data. Check your internet connection.")
        st.stop()

    # Signal cards
    cols = st.columns(5)
    for i, data in enumerate(results):
        with cols[i]:
            sig   = data['signal']
            color = "🟢" if sig == 'BUY' else ("🔴" if sig == 'SELL' else "⚪")
            delta = f"{(data['prob_up']-0.5)*100:+.1f}% edge"
            st.metric(
                label=f"{color} {data['ticker']}",
                value=f"${data['price']:.2f}",
                delta=delta
            )
            st.caption(f"**{sig}** · {data['prob_up']*100:.1f}% UP")

    st.divider()

    # Summary table
    st.subheader("📋 Signal Summary")
    table_data = []
    for d in results:
        sig = d['signal']
        stop = d['price'] * (1 - STOP_LOSS_PCT)
        tp   = d['price'] * (1 + TAKE_PROFIT_PCT)
        table_data.append({
            'Ticker'     : d['ticker'],
            'Name'       : d['name'],
            'Price'      : f"${d['price']:.2f}",
            'Signal'     : sig,
            'Confidence' : f"{d['prob_up']*100:.1f}%",
            'Stop Loss'  : f"${stop:.2f}",
            'Take Profit': f"${tp:.2f}",
        })
    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

    # Charts for each stock
    st.divider()
    st.subheader("📈 Price Charts with Signals")
    selected = st.selectbox("Select stock to view chart",
                            [d['ticker'] for d in results])
    sel_data = next(d for d in results if d['ticker'] == selected)
    st.plotly_chart(make_chart(sel_data), use_container_width=True)

    # Feature importance
    st.subheader("🔍 Model Feature Importance")
    st.plotly_chart(make_feature_chart(sel_data['feat_vals']),
                    use_container_width=True)

# ── PAGE 2: ANY STOCK LOOKUP ─────────────────────
elif page == "🔍 Any Stock Lookup":
    st.title("🔍 Stock Signal Lookup")
    st.caption("Enter any US stock ticker to get an AI trading signal.")

    col1, col2 = st.columns([3, 1])
    with col1:
        ticker_input = st.text_input(
            "Ticker Symbol",
            placeholder="e.g. NVDA, META, AMD, SPY, NFLX",
            label_visibility="collapsed"
        ).upper().strip()
    with col2:
        analyse = st.button("Analyse", type="primary", use_container_width=True)

    if ticker_input and analyse:
        with st.spinner(f"Analysing {ticker_input}..."):
            data = get_signal(ticker_input)

        if not data:
            st.error(f"Could not find '{ticker_input}'. Check the ticker symbol and try again.")
        else:
            sig   = data['signal']
            price = data['price']
            prob  = data['prob_up']

            # Signal banner
            if sig == 'BUY':
                st.success(f"## 🟢 BUY — {data['ticker']} ({data['name']})")
            elif sig == 'SELL':
                st.error(f"## 🔴 SELL / AVOID — {data['ticker']} ({data['name']})")
            else:
                st.info(f"## ⚪ HOLD — {data['ticker']} ({data['name']})")

            # Metrics row
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Current Price",  f"${price:.2f}")
            c2.metric("Prob UP",        f"{prob*100:.1f}%")
            c3.metric("Prob DOWN",      f"{(1-prob)*100:.1f}%")
            c4.metric("Stop Loss",      f"${price*(1-STOP_LOSS_PCT):.2f}")
            c5.metric("Take Profit",    f"${price*(1+TAKE_PROFIT_PCT):.2f}")

            if sig == 'BUY':
                risk   = POSITION_SIZE * STOP_LOSS_PCT
                reward = POSITION_SIZE * TAKE_PROFIT_PCT
                st.info(f"💰 Trade ${POSITION_SIZE:,} → Max loss **-${risk:.0f}** | Max gain **+${reward:.0f}** | R:R = 1:{reward/risk:.1f}")

            # Chart
            st.subheader("📈 Price Chart")
            st.plotly_chart(make_chart(data), use_container_width=True)

            # Feature breakdown
            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("🔍 Feature Importance")
                st.plotly_chart(make_feature_chart(data['feat_vals']),
                                use_container_width=True)
            with col_b:
                st.subheader("📊 Today's Feature Values")
                feat_df = pd.DataFrame({
                    'Feature': FEATURE_LABELS,
                    'Value'  : [f"{v:.4f}" for v in data['feat_vals']]
                })
                st.dataframe(feat_df, use_container_width=True, hide_index=True)

            # Save to history
            save_signal(ticker_input, sig, price, prob)
            st.caption(f"✅ Signal saved to history · Sector: {data['sector']}")

# ── PAGE 3: SIGNAL HISTORY ───────────────────────
elif page == "📜 Signal History":
    st.title("📜 Signal History")
    st.caption("Last 100 signals generated this session.")

    history = load_history()

    if not history:
        st.info("No signals yet. Use the Stock Lookup page to generate signals.")
    else:
        if st.button("🗑️ Clear History"):
            if os.path.exists(HISTORY_FILE):
                os.remove(HISTORY_FILE)
            st.rerun()

        df_hist = pd.DataFrame(history[::-1])
        df_hist.columns = ['Date', 'Ticker', 'Signal', 'Price', 'Prob UP (%)']

        # Colour rows by signal
        def highlight(row):
            if row['Signal'] == 'BUY':
                return ['background-color: #1a3a1a'] * len(row)
            elif row['Signal'] == 'SELL':
                return ['background-color: #3a1a1a'] * len(row)
            return [''] * len(row)

        st.dataframe(
            df_hist.style.apply(highlight, axis=1),
            use_container_width=True,
            hide_index=True
        )

        # Stats
        st.divider()
        st.subheader("📊 History Stats")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Signals", len(history))
        c2.metric("BUY signals",  sum(1 for h in history if h['signal'] == 'BUY'))
        c3.metric("SELL signals", sum(1 for h in history if h['signal'] == 'SELL'))