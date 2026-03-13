import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import joblib
import datetime
import plotly.graph_objects as go

# ----------------------------------------------
# LOAD MODEL + CONSTANTS
# ----------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEATURES = [
    'Close','Volume','RSI_14','EMA_12','EMA_26',
    'MACD','MACD_signal','BB_high','BB_low','Return_1','Volatility_10'
]
SEQ_LEN = 60
N_FEATURES = len(FEATURES)

# Hybrid Model (same architecture you trained)
class HybridStockPredictor(nn.Module):
    def __init__(self, input_dim, lstm_hidden=128, lstm_layers=2, trans_layers=2, nhead=4, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, lstm_hidden, num_layers=lstm_layers, batch_first=True, dropout=dropout)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, lstm_hidden))
        encoder_layer = nn.TransformerEncoderLayer(d_model=lstm_hidden, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)
        self.fc = nn.Sequential(nn.Linear(lstm_hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out + self.pos_emb[:, :lstm_out.size(1), :]
        trans_out = self.transformer(lstm_out)
        last = trans_out[:, -1, :]
        return self.fc(last)

# Load model
model = HybridStockPredictor(input_dim=N_FEATURES).to(DEVICE)
model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model.eval()

# Load scaler
scaler = joblib.load("scaler.save")

# ----------------------------------------------
# STREAMLIT UI
# ----------------------------------------------
st.title("📈 Real-Time Stock Price Predictor (LSTM + Transformer)")
st.caption("Powered by PyTorch • Live Data via Yahoo Finance • Engineered by Harsha")

ticker = st.text_input("Enter Stock Ticker (e.g., AAPL, MSFT, TSLA, RELIANCE.NS)", "AAPL")
days_to_predict = st.slider("Days to Predict Into Future", 1, 10, 1)

st.write("Fetching live data…")

# ----------------------------------------------
# FEATURE ENGINEERING (match training pipeline)
# ----------------------------------------------
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import BollingerBands

def engineer_features(df):
    df = df.copy()
    
    close = df["Close"].squeeze()
    df["RSI_14"] = RSIIndicator(close, window=14).rsi()
    df["EMA_12"] = EMAIndicator(close, window=12).ema_indicator()
    df["EMA_26"] = EMAIndicator(close, window=26).ema_indicator()
    
    macd_obj = MACD(close)
    df["MACD"] = macd_obj.macd()
    df["MACD_signal"] = macd_obj.macd_signal()

    bb = BollingerBands(close, window=20, window_dev=2)
    df["BB_high"] = bb.bollinger_hband()
    df["BB_low"] = bb.bollinger_lband()

    df["Return_1"] = df["Close"].pct_change()
    df["Volatility_10"] = df["Return_1"].rolling(10).std()

    df = df.dropna()
    return df

# ----------------------------------------------
# FETCH LIVE MARKET DATA
# ----------------------------------------------
data = yf.download(ticker, period="2y", interval="1d", auto_adjust=False, progress=False)

if data.empty:
    st.error("Invalid ticker or network error.")
    st.stop()

df = engineer_features(data)

scaled = scaler.transform(df[FEATURES])
X_sequence = scaled[-SEQ_LEN:]

# ----------------------------------------------
# MULTI-DAY PREDICTION LOOP
# ----------------------------------------------
future_predictions = []
current_seq = X_sequence.copy()

for _ in range(days_to_predict):
    inp = torch.tensor(current_seq, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    next_scaled = float(model(inp).cpu().detach().numpy()[0][0])

    # Prepare inverse scaling
    row = np.zeros(N_FEATURES)
    row[FEATURES.index("Close")] = next_scaled
    next_price = float(scaler.inverse_transform([row])[0][FEATURES.index("Close")])

    future_predictions.append(next_price)

    # Update rolling sequence
    next_row_scaled = current_seq[-1].copy()
    next_row_scaled[0] = next_scaled
    current_seq = np.vstack([current_seq[1:], next_row_scaled])

# ----------------------------------------------
# PLOT
# ----------------------------------------------
st.subheader("📊 Actual vs Predicted Prices")

future_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=days_to_predict)

fig = go.Figure()
fig.add_trace(go.Scatter(x=df.index[-100:], y=df["Close"].tail(100), name="Actual Price"))
fig.add_trace(go.Scatter(x=future_dates, y=future_predictions, name="Predicted", line=dict(dash="dash")))

st.plotly_chart(fig, width="stretch")

# ----------------------------------------------
# RAW OUTPUT
# ----------------------------------------------
st.subheader("📌 Predictions")
pred_df = pd.DataFrame({"Date": future_dates, "Predicted_Close": future_predictions})
st.dataframe(pred_df, width="stretch")

st.success("Prediction ready. Your model is doing real-time inference 👑")
