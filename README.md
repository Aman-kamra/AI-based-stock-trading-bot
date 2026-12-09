# 🤖 AI Stock Trading Bot

An AI-powered stock trading bot that predicts next-day price direction (UP/DOWN) 
using Machine Learning, technical indicators, and news sentiment analysis.

🌐 **Live App:** https://trading-bot-taksa.streamlit.app/

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Best ML Accuracy | 52.48% (XGBoost) |
| Backtest Return | **+88.72%** (2019–2026, unseen data) |
| Win Rate | 61.4% |
| Strategy | Stop Loss 3% · Take Profit 20% · Confidence ≥52% |

---

## 🧠 How It Works

1. Downloads live price data via Yahoo Finance API
2. Computes 8 technical indicators (RSI, MACD, Momentum, Volatility etc.)
3. Feeds features into a tuned XGBoost model
4. Outputs BUY / SELL / HOLD signal with confidence score
5. Applies risk management rules (stop-loss + take-profit)

---

## 📈 Models Trained & Compared

| Model | Accuracy |
|-------|----------|
| Random Forest | 53.44% |
| XGBoost (GridSearch tuned) | **52.48%** |
| LightGBM | 50.06% |
| Voting Ensemble (RF+XGB+LGBM) | 50.60% |
| LSTM Neural Network (PyTorch) | 52.77% peak |
| XGBoost + News Sentiment | 50.86% (GOOGL: 55.77%) |

---

## 🗂️ Project Structure
trading-bot/
├── app.py                      # Streamlit web dashboard
├── live_signal_bot.py          # Terminal signal bot
├── get_data.py                 # Download price data
├── features.py                 # Feature engineering
├── train_xgboost.py            # XGBoost training
├── train_lstm.py               # LSTM neural network
├── tune_xgboost.py             # GridSearchCV tuning
├── walk_forward.py             # Walk-forward validation
├── backtest_proper.py          # Out-of-sample backtesting
├── process_sentiment.py        # News sentiment (VADER)
├── xgboost_tuned_model.pkl     # Best trained model
└── requirements.txt            # Dependencies

---

## 🚀 Run Locally

```bash
git clone https://github.com/taksayadav/trading-bot.git
cd trading-bot
pip install -r requirements.txt
streamlit run app.py
```

---

## 📰 Data Sources

- **Price data:** Yahoo Finance via yfinance (20 years, 5 stocks)
- **Market data:** VIX fear index + S&P 500 (SPY)
- **News sentiment:** Kaggle DJIA + Reddit dataset (73,608 headlines, 2008–2016)
- **Sentiment scoring:** VADER (vaderSentiment)

---

## 🔬 Key Findings

- Next-day price prediction plateaus at **49–54%** using public price data alone — consistent with Efficient Market Hypothesis
- **Risk management matters more than accuracy** — 52% accuracy with tight stop-loss (3%) and wide take-profit (20%) produces +88.72% return
- **News sentiment** ranked as top 3 most important features — GOOGL reached 55.77% accuracy with Reddit sentiment
- **Out-of-sample validation** confirmed the strategy is real edge, not overfitting — test period (2019–2026) beat training period return

---

## ⚠️ Disclaimer

This project is for **educational purposes only** and does not constitute financial advice. 
Past backtest performance does not guarantee future returns. 
Always paper trade before using real money.

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.14-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Plotly](https://img.shields.io/badge/Plotly-Charts-purple)
![yfinance](https://img.shields.io/badge/yfinance-Data-green)
