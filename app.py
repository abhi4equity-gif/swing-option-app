import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, date
import os

# --- MOBILE APP CONFIGURATION ---
st.set_page_config(
    page_title="F&O Swing Pro",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom Mobile UI Styling
st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        height: 3.2em;
        font-weight: 700;
        border-radius: 12px;
        background-color: #0066cc;
        color: white;
        border: none;
    }
    .stButton>button:hover { background-color: #0052a3; color: white; }
    div[data-testid="stMetricValue"] { font-size: 1.35rem; font-weight: 700; }
    </style>
""", unsafe_allow_html=True)

st.title("📈 F&O Swing Pro Terminal")
st.caption("No-API Mobile Scanner • Charts • ₹4L Risk Engine • Expiry Guard")

# --- TOP RISK BAR (Always accessible on Mobile) ---
with st.expander("⚙️ Capital & Risk Rules (₹4,00,000 Base)", expanded=False):
    c_cap, c_risk = st.columns(2)
    with c_cap:
        capital = st.number_input("Total Capital (₹)", value=400000, step=10000)
    with c_risk:
        risk_pct = st.slider("Max Risk / Trade (%)", 1.0, 5.0, 2.5, 0.5)
    max_risk_amt = capital * (risk_pct / 100)
    st.info(f"🛡️ **Max Loss Limit per Trade:** ₹{max_risk_amt:,.0f} | **Golden Rule:** 15 तारीख के बाद Next-Month ATM/1-ITM स्ट्राइक चुनें।")

# Top 45 Liquid NSE F&O Stocks with NSE Lot Sizes
FNO_UNIVERSE = {
    "SIEMENS.NS": 175, "RELIANCE.NS": 250, "HDFCBANK.NS": 550, "ICICIBANK.NS": 700,
    "INFY.NS": 400, "TCS.NS": 175, "LT.NS": 150, "SBIN.NS": 750,
    "AXISBANK.NS": 625, "BAJFINANCE.NS": 125, "TATAMOTORS.NS": 550, "SUNPHARMA.NS": 350,
    "M&M.NS": 175, "BHARTIARTL.NS": 475, "KOTAKBANK.NS": 400, "MARUTI.NS": 50,
    "NTPC.NS": 1500, "TITAN.NS": 175, "ULTRACEMCO.NS": 50, "ADANIENT.NS": 300,
    "ADANIPORTS.NS": 400, "POWERGRID.NS": 1800, "ASIANPAINT.NS": 200, "HCLTECH.NS": 350,
    "WIPRO.NS": 1500, "TECHM.NS": 600, "HINDALCO.NS": 1400, "TATASTEEL.NS": 5500,
    "JSWSTEEL.NS": 675, "INDUSINDBK.NS": 500, "BAJAJFINSV.NS": 500, "GRASIM.NS": 250,
    "CIPLA.NS": 325, "DRREDDY.NS": 625, "DIVISLAB.NS": 100, "EICHERMOT.NS": 175,
    "HEROMOTOCO.NS": 150, "BPCL.NS": 1800, "ONGC.NS": 1925, "COALINDIA.NS": 2100,
    "TRENT.NS": 100, "BEL.NS": 2850, "HAL.NS": 150, "DLF.NS": 825, "ZOMATO.NS": 2000
}

# --- INDICATOR FUNCTIONS ---
def add_indicators(df):
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA200'] = df['Close'].ewm(span=200, adjust=False).mean()
    df['Vol_Avg20'] = df['Volume'].rolling(20).mean()
    df['High20'] = df['High'].rolling(20).max().shift(1)
    
    # Wilder's RSI (14)
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # ADX & +DI/-DI (14)
    high, low, close = df['High'], df['Low'], df['Close']
    plus_dm = high.diff()
    minus_dm = low.diff().abs()
    plus_dm = np.where((plus_dm > minus_dm) & (plus_dm > 0), plus_dm, 0.0)
    minus_dm = np.where((minus_dm > high.diff()) & (low.diff() < 0), minus_dm, 0.0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    df['+DI'] = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr)
    df['-DI'] = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr)
    dx = (abs(df['+DI'] - df['-DI']) / (df['+DI'] + df['-DI'])) * 100
    df['ADX'] = dx.ewm(alpha=1/14, adjust=False).mean()
    return df

@st.cache_data(ttl=900)
def fetch_stock_data(ticker, period="1y"):
    df = yf.download(ticker, period=period, interval="1d", progress=False)
    if not df.empty:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = add_indicators(df)
    return df

# --- 4 MOBILE TABS ---
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Scanner", "📊 Chart", "🧮 Lot Calc", "📓 Journal"])

# ==========================================
# TAB 1: AUTO SWING SCANNER
# ==========================================
with tab1:
    st.subheader("Daily F&O Breakout & Momentum Scanner")
    mode = st.radio("Display:", ["🔥 Strong Setups Only", "📋 All 45 F&O Stocks"], horizontal=True)
    
    if st.button("🚀 Scan 45 F&O Stocks Now"):
        results = []
        bar = st.progress(0)
        status = st.empty()
        tickers = list(FNO_UNIVERSE.keys())
        
        for i, t in enumerate(tickers):
            clean_name = t.replace(".NS", "")
            status.text(f"Analyzing {clean_name} ({i+1}/{len(tickers)})...")
            try:
                df = fetch_stock_data(t, period="1y")
                if len(df) > 50:
                    last = df.iloc[-1]
                    close_p = float(last['Close'])
                    high20 = float(last['High20'])
                    ema20 = float(last['EMA20'])
                    ema50 = float(last['EMA50'])
                    rsi_v = float(last['RSI'])
                    adx_v = float(last['ADX'])
                    p_di = float(last['+DI'])
                    m_di = float(last['-DI'])
                    vol_x = float(last['Volume'] / last['Vol_Avg20'])
                    
                    bull_adx = adx_v > 25 and p_di > m_di
                    ideal_rsi = 55 <= rsi_v <= 74
                    is_brk = close_p > high20 and vol_x >= 1.5
                    is_pb = (close_p > ema20 > ema50) and (abs(close_p - ema20)/ema20 < 0.015) and bull_adx
                    
                    sig = "Neutral"
                    if is_brk and bull_adx and ideal_rsi:
                        sig = "🔥 A+ Setup"
                    elif rsi_v > 75 and (is_brk or close_p > ema20):
                        sig = "⚠️ Overbought (RSI>75)"
                    elif is_brk and ideal_rsi:
                        sig = "🚀 20D Breakout"
                    elif is_pb and (50 <= rsi_v <= 68):
                        sig = "✅ 20 EMA Bounce"
                    elif close_p > ema20 > ema50 and bull_adx and ideal_rsi:
                        sig = "📈 Uptrend"
                        
                    if mode == "📋 All 45 F&O Stocks" or sig != "Neutral":
                        results.append({
                            "Stock": clean_name,
                            "Close": round(close_p, 1),
                            "Setup": sig,
                            "RSI": round(rsi_v, 1),
                            "ADX": round(adx_v, 1),
                            "Vol": f"{round(vol_x, 1)}x",
                            "SL Zone": round(ema20, 1)
                        })
            except Exception:
                pass
            bar.progress((i + 1) / len(tickers))
            
        status.empty()
        if results:
            res_df = pd.DataFrame(results)
            st.success(f"✅ {len(res_df)} Stocks Filtered!")
            st.dataframe(res_df, use_container_width=True, hide_index=True)
        else:
            st.warning("आज कोई A+ ब्रेकआउट नहीं मिला। 'All 45 F&O Stocks' चुनकर वॉचलिस्ट देखें।")

# ==========================================
# TAB 2: INTERACTIVE CANDLESTICK & RSI CHART
# ==========================================
with tab2:
    st.subheader("Technical Chart (Candles + EMA + RSI)")
    stock_names = [k.replace(".NS", "") for k in FNO_UNIVERSE.keys()]
    selected_stock = st.selectbox("Select F&O Stock:", stock_names, index=0)
    
    df_chart = fetch_stock_data(f"{selected_stock}.NS", period="6mo")
    if not df_chart.empty:
        last_c = df_chart.iloc[-1]
        m1, m2, m3 = st.columns(3)
        m1.metric("Spot Price", f"₹{last_c['Close']:,.1f}")
        m2.metric("RSI (14)", f"{last_c['RSI']:.1f}")
        m3.metric("ADX (14)", f"{last_c['ADX']:.1f}")
        
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.72, 0.28])
        
        # Candlesticks
        fig.add_trace(go.Candlestick(
            x=df_chart.index, open=df_chart['Open'], high=df_chart['High'],
            low=df_chart['Low'], close=df_chart['Close'], name="Price"
        ), row=1, col=1)
        
        # EMAs
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['EMA20'], line=dict(color='#00b4d8', width=1.5), name="20 EMA"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['EMA50'], line=dict(color='#ffb703', width=1.5), name="50 EMA"), row=1, col=1)
        
        # RSI
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['RSI'], line=dict(color='#9b5de5', width=2), name="RSI"), row=2, col=1)
        fig.add_hline(y=75, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=55, line_dash="dash", line_color="green", row=2, col=1)
        
        fig.update_layout(height=480, xaxis_rangeslider_visible=False, margin=dict(l=5, r=5, t=20, b=10), showlegend=True, legend=dict(orientation="h", y=1.05))
        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# TAB 3: SMART LOT & RISK CALCULATOR
# ==========================================
with tab3:
    st.subheader("Position Sizing & Pre-Trade Checklist")
    calc_stock = st.selectbox("Stock (Auto Lot Size):", stock_names, index=0, key="calc_stk")
    default_lot = FNO_UNIVERSE[f"{calc_stock}.NS"]
    
    c1, c2 = st.columns(2)
    with c1:
        lot_size = st.number_input("Lot Size", value=default_lot, step=25)
        entry_p = st.number_input("Entry Premium (₹)", value=85.0, step=1.0)
    with c2:
Use code with caution.
sl_p = st.number_input("Stop-Loss Premium (₹)", value=55.0, step=1.0)
tgt_p = st.number_input("Target Premium (₹)", value=145.0, step=1.0)
risk_unit = entry_p - sl_p
if risk_unit > 0:
risk_lot = risk_unit * lot_size
rec_lots = max(1, int(max_risk_amt // risk_lot))
cap_used = rec_lots * entry_p * lot_size
tot_risk = rec_lots * risk_lot
tot_prof = rec_lots * (tgt_p - entry_p) * lot_size
st.divider()
col_a, col_b = st.columns(2)
col_a.metric("Recommended Lots", f"{rec_lots} Lots ({rec_lots*lot_size} Qty)")
col_b.metric("Capital Required", f"₹{cap_used:,.0f}")
col_c, col_d = st.columns(2)
col_c.metric("Max Risk at SL", f"-₹{tot_risk:,.0f}", delta=f"-{round(tot_risk/capital*100,1)}% Cap", delta_color="inverse")
col_d.metric("Est. Target Profit", f"+₹{tot_prof:,.0f}", delta=f"1:{round(tot_prof/tot_risk, 1)} R:R")
st.markdown("#### ✅ Pre-Order Checklist")
chk1 = st.checkbox("Spot ने 2:45 PM के बाद लेवल के ऊपर क्लोज़िंग दी है?")
chk2 = st.checkbox("Next-Month ATM या 1-ITM स्ट्राइक चुनी है?")
chk3 = st.checkbox("Limit Order लगा रहे हैं (Market Order नहीं)?")
if chk1 and chk2 and chk3:
st.success("🎯 सभी नियम पूरे हैं! आप अनुशासन के साथ ट्रेड ले सकते हैं।")
else:
st.error("Stop-Loss प्रीमियम हमेशा Entry प्रीमियम से कम होना चाहिए।")

==========================================


TAB 4: TRADE JOURNAL & 5-DAY EXPIRY GUARD


==========================================

with tab4:
st.subheader("Active Positions & Physical Settlement Guard")
JOURNAL_FILE = "swing_journal.csv"
if os.path.exists(JOURNAL_FILE):
j_df = pd.read_csv(JOURNAL_FILE)
else:
j_df = pd.DataFrame(columns=["Contract", "Lots", "Entry", "SL", "Expiry", "Status"])
today = date.today()
if not j_df.empty:
open_trades = j_df[j_df["Status"] == "OPEN"]
for _, row in open_trades.iterrows():
exp_date = datetime.strptime(str(row["Expiry"]), "%Y-%m-%d").date()
days_left = (exp_date - today).days
if days_left <= 5:
st.error(f"🚨 PHYSICAL DELIVERY ALERT: {row['Contract']} की एक्सपायरी में सिर्फ़ {days_left} दिन बचे हैं! भारी मार्जिन पेनल्टी से बचने के लिए आज ही स्क्वायर-ऑफ करें।")
elif days_left <= 8:
st.warning(f"⚠️ Expiry Approaching: {row['Contract']} में {days_left} दिन बाकी हैं।")
with st.expander("➕ नया ट्रेड सेव करें (Add Trade)", expanded=True):
t_contract = st.text_input("Contract (e.g. SIEMENS JAN 4000 CE)", "SIEMENS JAN 4000 CE")
jc1, jc2 = st.columns(2)
with jc1:
t_lots = st.number_input("Lots", value=3, step=1)
t_entry = st.number_input("Entry (₹)", value=85.0)
with jc2:
t_sl = st.number_input("SL (₹)", value=55.0)
t_exp = st.date_input("Expiry Date", value=date(2027, 1, 25))
if st.button("💾 Save Trade"):
new_row = pd.DataFrame([{
"Contract": t_contract, "Lots": t_lots, "Entry": t_entry,
"SL": t_sl, "Expiry": str(t_exp), "Status": "OPEN"
}])
j_df = pd.concat([j_df, new_row], ignore_index=True)
j_df.to_csv(JOURNAL_FILE, index=False)
st.success("✅ ट्रेड जर्नल में सेव हो गया!")
st.rerun()
if not j_df.empty:
st.dataframe(j_df, use_container_width=True, hide_index=True)
col_dl, col_clr = st.columns(2)
with col_dl:
st.download_button("📥 Download CSV Backup", j_df.to_csv(index=False), "my_swing_trades.csv", "text/csv")
with col_clr:
if st.button("🗑️ Clear Journal"):
os.remove(JOURNAL_FILE)
st.rerun()
