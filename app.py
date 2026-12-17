import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, date
import os

st.set_page_config(page_title="F&O Swing Pro v2", page_icon="📈", layout="centered", initial_sidebar_state="collapsed")
st.title("📈 F&O Swing Pro v2.0")
st.caption("Nifty Regime • Weekly+Daily MTF • ATR Targets • P&L Journal")

with st.expander("⚙️ Capital & Risk Rules (₹4,00,000 Base)", expanded=False):
    c_cap, c_risk = st.columns(2)
    capital = c_cap.number_input("Total Capital (₹)", value=400000, step=10000)
    risk_pct = c_risk.slider("Max Risk / Trade (%)", 1.0, 5.0, 2.5, 0.5)
    max_risk_amt = capital * (risk_pct / 100)
    st.info(f"Max Loss Limit/Trade: ₹{max_risk_amt:,.0f}")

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
    "TRENT.NS": 100, "BEL.NS": 2850, "HAL.NS": 150, "DLF.NS": 825, "ZOMATO.NS": 2000,
    "PFC.NS": 1300, "RECLTD.NS": 1000, "BHEL.NS": 2625, "IRCTC.NS": 875,
    "BANKBARODA.NS": 2925, "PNB.NS": 8000, "CANBK.NS": 6750, "FEDERALBNK.NS": 5000,
    "IDFCFIRSTB.NS": 7500, "CHOLAFIN.NS": 625, "SHRIRAMFIN.NS": 150, "MUTHOOTFIN.NS": 275,
    "TVSMOTOR.NS": 350, "BAJAJ-AUTO.NS": 75, "ASHOKLEY.NS": 2500, "BHARATFORG.NS": 500,
    "LUPIN.NS": 425, "AUROPHARMA.NS": 550, "APOLLOHOSP.NS": 125, "MAXHEALTH.NS": 525,
    "HINDUNILVR.NS": 300, "ITC.NS": 1600, "NESTLEIND.NS": 250, "TATACONSUM.NS": 450,
    "VBL.NS": 875, "GODREJCP.NS": 500, "DABUR.NS": 1250, "MARICO.NS": 1200,
    "HAVELLS.NS": 500, "POLYCAB.NS": 125, "DIXON.NS": 50, "ABB.NS": 125,
    "CUMMINSIND.NS": 300, "INDIGO.NS": 150, "JIOFIN.NS": 2350, "MAZDOCK.NS": 175
}

def get_strike_step(price):
    if price < 150: return 2.5
    elif price < 300: return 5
    elif price < 750: return 10
    elif price < 1500: return 20
    elif price < 6000: return 50
    else: return 100

def add_indicators(df):
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['Vol_Avg20'] = df['Volume'].rolling(20).mean()
    df['High20'] = df['High'].rolling(20).max().shift(1)
    df['Low20'] = df['Low'].rolling(20).min().shift(1)
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.ewm(alpha=1/14, adjust=False).mean() / loss.ewm(alpha=1/14, adjust=False).mean()
    df['RSI'] = 100 - (100 / (1 + rs))
    high, low, close = df['High'], df['Low'], df['Close']
    plus_dm = np.where((high.diff() > low.diff().abs()) & (high.diff() > 0), high.diff(), 0.0)
    minus_dm = np.where((low.diff().abs() > high.diff()) & (low.diff() < 0), low.diff().abs(), 0.0)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    df['ATR'] = atr
    df['+DI'] = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr)
    df['-DI'] = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr)
    dx = (abs(df['+DI'] - df['-DI']) / (df['+DI'] + df['-DI'])) * 100
    df['ADX'] = dx.ewm(alpha=1/14, adjust=False).mean()
    return df

@st.cache_data(ttl=900)
def fetch_stock_data(ticker, period="1y", interval="1d"):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if not df.empty:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = add_indicators(df)
    return df

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Scanner", "📊 Chart", "🎯 Strike & Lot", "📓 Journal"])
with tab1:
    st.subheader("1. Nifty 50 Market Regime Guard")
    nifty_df = fetch_stock_data("^NSEI", period="6mo", interval="1d")
    if not nifty_df.empty:
        n_last = nifty_df.iloc[-1]
        n_close, n_ema20, n_rsi = float(n_last['Close']), float(n_last['EMA20']), float(n_last['RSI'])
        if n_close > n_ema20 and n_rsi > 50:
            st.success(f"🟢 **Nifty Bullish ({n_close:,.0f} > 20 EMA {n_ema20:,.0f} | RSI {n_rsi:.1f}):** बाज़ार तेज़ी में है—Call (CE) सेटअप को प्राथमिकता दें।")
        elif n_close < n_ema20 and n_rsi < 50:
            st.error(f"🔴 **Nifty Bearish ({n_close:,.0f} < 20 EMA {n_ema20:,.0f} | RSI {n_rsi:.1f}):** बाज़ार कमज़ोर है—Put (PE) या केवल डिफेंसिव सेक्टर चुनें।")
        else:
            st.warning(f"🟡 **Nifty Sideways ({n_close:,.0f} | RSI {n_rsi:.1f}):** बाज़ार कंसोलिडेट कर रहा है—केवल A+ MTF ब्रेकआउट ही चुनें।")
    st.subheader("2. Weekly + Daily MTF Scanner")
    direction = st.radio("Trade Side:", ["🟢 Bullish (Call)", "🔴 Bearish (Put)", "⚡ Both"], horizontal=True)
    mode = st.radio("Filter:", ["🔥 Strong Setups Only", "📋 All 80 Stocks"], horizontal=True)
    if st.button("🚀 Scan 80 F&O Stocks (Weekly + Daily)"):
        results = []
        bar = st.progress(0)
        tickers = list(FNO_UNIVERSE.keys())
        for i, t in enumerate(tickers):
            try:
                df = fetch_stock_data(t, period="1y", interval="1d")
                if len(df) > 50:
                    last = df.iloc[-1]
                    ema100 = float(df['Close'].ewm(span=100, adjust=False).mean().iloc[-1])
                    close_p, high20, low20 = float(last['Close']), float(last['High20']), float(last['Low20'])
                    ema20, ema50, rsi_v, adx_v = float(last['EMA20']), float(last['EMA50']), float(last['RSI']), float(last['ADX'])
                    w_bull = close_p > ema100
                    w_bear = close_p < ema100
                    vol_x = float(last['Volume'] / last['Vol_Avg20'])
                    bull_adx = adx_v > 25 and float(last['+DI']) > float(last['-DI'])
                    bear_adx = adx_v > 25 and float(last['-DI']) > float(last['+DI'])
                    is_brk_up = close_p > high20 and vol_x >= 1.5
                    is_brk_dn = close_p < low20 and vol_x >= 1.5
                    is_pb_up = (close_p > ema20 > ema50) and (abs(close_p - ema20)/ema20 < 0.015) and bull_adx
                    is_pb_dn = (close_p < ema20 < ema50) and (abs(close_p - ema20)/ema20 < 0.015) and bear_adx
                    sig, side = "Neutral", "None"
                    if is_brk_up and bull_adx and (55 <= rsi_v <= 74) and w_bull:
                        sig, side = "🔥 A+ Call (W+D)", "Bull"
                    elif is_brk_up and (55 <= rsi_v <= 74):
                        sig, side = "🚀 20D Breakout", "Bull"
                    elif is_pb_up and (50 <= rsi_v <= 68):
                        sig, side = "✅ 20 EMA Bounce", "Bull"
                    elif is_brk_dn and bear_adx and (26 <= rsi_v <= 45) and w_bear:
                        sig, side = "🩸 A+ Put (W+D)", "Bear"
                    elif is_brk_dn and (26 <= rsi_v <= 45):
                        sig, side = "📉 20D Breakdown", "Bear"
                    elif is_pb_dn and (32 <= rsi_v <= 50):
                        sig, side = "🔻 20 EMA Reject", "Bear"
                    show_row = (mode == "📋 All 80 Stocks") or (sig != "Neutral" and (direction == "⚡ Both" or (direction == "🟢 Bullish (Call)" and side == "Bull") or (direction == "🔴 Bearish (Put)" and side == "Bear")))
                    if show_row:
                        mtf_tag = "🟢 W-Up" if w_bull else "🔴 W-Dn"
                        results.append({"Stock": t.replace(".NS", ""), "Close": round(close_p, 1), "Setup": sig, "MTF": mtf_tag, "RSI": round(rsi_v, 1), "ADX": round(adx_v, 1), "Vol": f"{round(vol_x, 1)}x"})
            except Exception:
                pass
            bar.progress((i + 1) / len(tickers))
                    vol_x = float(last['Volume'] / last['Vol_Avg20'])
                    bull_adx = adx_v > 25 and float(last['+DI']) > float(last['-DI'])
                    bear_adx = adx_v > 25 and float(last['-DI']) > float(last['+DI'])
                    is_brk_up = close_p > high20 and vol_x >= 1.5
                    is_brk_dn = close_p < low20 and vol_x >= 1.5
                    is_pb_up = (close_p > ema20 > ema50) and (abs(close_p - ema20)/ema20 < 0.015) and bull_adx
                    is_pb_dn = (close_p < ema20 < ema50) and (abs(close_p - ema20)/ema20 < 0.015) and bear_adx
                    sig, side = "Neutral", "None"
                    if is_brk_up and bull_adx and (55 <= rsi_v <= 74) and w_bull:
                        sig, side = "🔥 A+ Call (W+D)", "Bull"
                    elif is_brk_up and (55 <= rsi_v <= 74):
                        sig, side = "🚀 20D Breakout", "Bull"
                    elif is_pb_up and (50 <= rsi_v <= 68) and w_bull:
                        sig, side = "✅ 20 EMA Bounce", "Bull"
                    elif is_brk_dn and bear_adx and (26 <= rsi_v <= 45) and w_bear:
                        sig, side = "🩸 A+ Put (W+D)", "Bear"
                    elif is_brk_dn and (26 <= rsi_v <= 45):
                        sig, side = "📉 20D Breakdown", "Bear"
                    elif is_pb_dn and (32 <= rsi_v <= 50) and w_bear:
                        sig, side = "🔻 20 EMA Reject", "Bear"
                    show_row = (mode == "📋 All 80 Stocks") or (sig != "Neutral" and (direction == "⚡ Both" or (direction == "🟢 Bullish (Call)" and side == "Bull") or (direction == "🔴 Bearish (Put)" and side == "Bear")))
                    if show_row:
                        mtf_tag = "🟢 W-Up" if w_bull else "🔴 W-Dn"
                        results.append({"Stock": t.replace(".NS", ""), "Close": round(close_p, 1), "Setup": sig, "MTF": mtf_tag, "RSI": round(rsi_v, 1), "ADX": round(adx_v, 1), "Vol": f"{round(vol_x, 1)}x"})
            except Exception:
                pass
            bar.progress((i + 1) / len(tickers))
        if results:
            st.success(f"✅ {len(results)} Stocks Filtered!")
            st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
        else:
            st.warning("इस फ़िल्टर में अभी कोई सेटअप नहीं मिला। 'Both' या 'All 80 Stocks' चुनकर देखें।")

with tab2:
    st.subheader("ATR Levels & Candlestick Chart")
    stock_names = sorted([k.replace(".NS", "") for k in FNO_UNIVERSE.keys()])
    default_idx = stock_names.index("SIEMENS") if "SIEMENS" in stock_names else 0
    selected_stock = st.selectbox("Select F&O Stock:", stock_names, index=default_idx)
    df_chart = fetch_stock_data(f"{selected_stock}.NS", period="6mo", interval="1d")
    if not df_chart.empty:
        last_c = df_chart.iloc[-1]
        spot_v, atr_v = float(last_c['Close']), float(last_c['ATR'])
        spot_sl = spot_v - (1.2 * atr_v)
        spot_t1 = spot_v + (1.5 * atr_v)
        spot_t2 = spot_v + (2.5 * atr_v)
        m1, m2, m3 = st.columns(3)
        m1.metric("Spot", f"₹{spot_v:,.1f}")
        m2.metric("RSI / ADX", f"{last_c['RSI']:.0f} / {last_c['ADX']:.0f}")
        m3.metric("ATR (14)", f"₹{atr_v:.1f}")
        a1, a2, a3 = st.columns(3)
        a1.metric("🛑 Spot SL", f"₹{spot_sl:,.1f}")
        a2.metric("🎯 Target 1", f"₹{spot_t1:,.1f}")
        a3.metric("🚀 Target 2", f"₹{spot_t2:,.1f}")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.72, 0.28])
        fig.add_trace(go.Candlestick(x=df_chart.index, open=df_chart['Open'], high=df_chart['High'], low=df_chart['Low'], close=df_chart['Close'], name="Price"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['EMA20'], line=dict(color='#00b4d8', width=1.5), name="20 EMA"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['EMA50'], line=dict(color='#ffb703', width=1.5), name="50 EMA"), row=1, col=1)
        fig.add_hline(y=spot_sl, line_dash="dot", line_color="red", row=1, col=1)
        fig.add_hline(y=spot_t1, line_dash="dot", line_color="green", row=1, col=1)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['RSI'], line=dict(color='#9b5de5', width=2), name="RSI"), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
        fig.update_layout(height=460, xaxis_rangeslider_visible=False, margin=dict(l=5, r=5, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
with tab3:
    st.subheader("🎯 Auto Strike, ATR & Order Slicing")
    calc_stock = st.selectbox("Select Stock:", stock_names, index=default_idx, key="calc_stk")
    opt_type = st.radio("Option Direction:", ["🟢 Call (CE - तेज़ी)", "🔴 Put (PE - मंदी)"], horizontal=True)
    df_s = fetch_stock_data(f"{calc_stock}.NS", period="3mo", interval="1d")
    live_spot = float(df_s.iloc[-1]['Close']) if not df_s.empty else 1000.0
    live_atr = float(df_s.iloc[-1]['ATR']) if not df_s.empty else 20.0
    step = get_strike_step(live_spot)
    atm_strike = round(live_spot / step) * step
    itm_strike = atm_strike - step if "Call" in opt_type else atm_strike + step
    otm_strike = atm_strike + step if "Call" in opt_type else atm_strike - step
    opt_suffix = "CE" if "Call" in opt_type else "PE"
    exp_advice = "Next Month (अगले महीने की एक्सपायरी - 15 तारीख नियम)" if date.today().day >= 15 else "Current Month"
    st.info(f"📍 **{calc_stock} Spot:** ₹{live_spot:,.2f} | **Expiry:** {exp_advice}")
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("🛡️ Safe (1-ITM)", f"{itm_strike:g} {opt_suffix}", "Delta ~0.60")
    sc2.metric("🎯 Best (ATM)", f"{atm_strike:g} {opt_suffix}", "Delta ~0.50")
    sc3.metric("⚡ Aggressive", f"{otm_strike:g} {opt_suffix}", "Delta ~0.40")
    if "Call" in opt_type:
        st.caption(f"📊 **Spot ATR Levels:** SL ₹{live_spot - 1.2*live_atr:,.1f} | Target 1: ₹{live_spot + 1.5*live_atr:,.1f} | Target 2: ₹{live_spot + 2.5*live_atr:,.1f}")
    else:
        st.caption(f"📊 **Spot ATR Levels:** SL ₹{live_spot + 1.2*live_atr:,.1f} | Target 1: ₹{live_spot - 1.5*live_atr:,.1f} | Target 2: ₹{live_spot - 2.5*live_atr:,.1f}")
    st.divider()
    c1, c2 = st.columns(2)
    lot_size = c1.number_input("Lot Size", value=FNO_UNIVERSE[f"{calc_stock}.NS"], step=25)
    entry_p = c1.number_input("Entry Premium (₹)", value=85.0, step=1.0)
    sl_p = c2.number_input("Stop-Loss Premium (₹)", value=55.0, step=1.0)
    tgt_p = c2.number_input("Target Premium (₹)", value=145.0, step=1.0)
    risk_unit = entry_p - sl_p
    if risk_unit > 0:
        risk_lot = risk_unit * lot_size
        rec_lots = max(1, int(max_risk_amt // risk_lot))
        cap_used = rec_lots * entry_p * lot_size
        tot_risk = rec_lots * risk_lot
        tot_prof = rec_lots * (tgt_p - entry_p) * lot_size
        col_a, col_b = st.columns(2)
        col_a.metric("Recommended Lots", f"{rec_lots} Lots ({rec_lots*lot_size} Qty)")
        col_b.metric("Capital Required", f"₹{cap_used:,.0f}")
        col_c, col_d = st.columns(2)
        col_c.metric("Max Risk at SL", f"-₹{tot_risk:,.0f}", delta=f"-{round(tot_risk/capital*100,1)}% Cap", delta_color="inverse")
        col_d.metric("Est. Target Profit", f"+₹{tot_prof:,.0f}", delta=f"1:{round(tot_prof/tot_risk, 1)} R:R")
        t1_lots = max(1, int(np.ceil(rec_lots * 0.6)))
        t2_lots = rec_lots - t1_lots
        st.success(f"📋 **Order Slicing Plan:** Tranche 1 में **{t1_lots} लॉट** लिमिट ऑर्डर से लें। फॉलो-थ्रू मिलने पर Tranche 2 में **{t2_lots} लॉट** जोड़ें। Target 1 पर **{t1_lots} लॉट** बुक करके बाकी का SL कॉस्ट (₹{entry_p}) पर ले आएं।")
    else:
        st.error("Stop-Loss प्रीमियम हमेशा Entry प्रीमियम से कम रखें।")

with tab4:
    st.subheader("📓 Trade Journal, P&L & Expiry Guard")
    JOURNAL_FILE = "swing_journal_v2.csv"
    cols = ["Contract", "Lots", "LotSize", "Entry", "SL", "Exit", "Expiry", "Status", "PnL"]
    j_df = pd.read_csv(JOURNAL_FILE) if os.path.exists(JOURNAL_FILE) else pd.DataFrame(columns=cols)
    today = date.today()
    if not j_df.empty:
        closed_df = j_df[j_df["Status"] == "CLOSED"]
        tot_pnl = float(closed_df["PnL"].sum()) if not closed_df.empty else 0.0
        wins = len(closed_df[closed_df["PnL"] > 0]) if not closed_df.empty else 0
        win_rate = (wins / len(closed_df) * 100) if len(closed_df) > 0 else 0.0
        pm1, pm2, pm3 = st.columns(3)
        pm1.metric("Net Realized P&L", f"₹{tot_pnl:,.0f}")
        pm2.metric("Win Rate", f"{win_rate:.0f}%")
        pm3.metric("Open Trades", f"{len(j_df[j_df['Status'] == 'OPEN'])}")
        for _, row in j_df[j_df["Status"] == "OPEN"].iterrows():
            days_left = (datetime.strptime(str(row["Expiry"]), "%Y-%m-%d").date() - today).days
            if days_left <= 5:
                st.error(f"🚨 **PHYSICAL DELIVERY ALERT:** `{row['Contract']}` की एक्सपायरी में सिर्फ़ **{days_left} दिन** बचे हैं! आज ही स्क्वायर-ऑफ करें।")
    with st.expander("➕ नया ट्रेड जोड़ें (Add Open Trade)", expanded=False):
        t_contract = st.text_input("Contract", "SIEMENS JAN 3800 CE")
        jc1, jc2 = st.columns(2)
        t_lots = jc1.number_input("Lots", value=3, step=1, key="j_lots")
        t_lsize = jc1.number_input("Lot Size", value=175, step=25, key="j_lsize")
        t_entry = jc2.number_input("Entry (₹)", value=85.0, key="j_entry")
        t_sl = jc2.number_input("SL (₹)", value=55.0, key="j_sl")
        t_exp = st.date_input("Expiry Date", value=date(2027, 1, 25))
        if st.button("💾 Save Open Trade"):
            new_row = pd.DataFrame([{"Contract": t_contract, "Lots": t_lots, "LotSize": t_lsize, "Entry": t_entry, "SL": t_sl, "Exit": 0.0, "Expiry": str(t_exp), "Status": "OPEN", "PnL": 0.0}])
            j_df = pd.concat([j_df, new_row], ignore_index=True)
            j_df.to_csv(JOURNAL_FILE, index=False)
            st.success("✅ ट्रेड सेव हो गया!")
            st.rerun()
    open_list = j_df[j_df["Status"] == "OPEN"] if not j_df.empty else pd.DataFrame()
    if not open_list.empty:
        with st.expander("✅ ट्रेड बंद करें और P&L दर्ज करें (Close Trade)", expanded=False):
            close_idx = st.selectbox("Select Open Trade:", open_list.index, format_func=lambda x: f"{j_df.loc[x, 'Contract']} ({j_df.loc[x, 'Lots']} Lots)")
            exit_price = st.number_input("Exit Premium (₹)", value=120.0, step=1.0)
            if st.button("🏁 Close Trade & Update P&L"):
                row_c = j_df.loc[close_idx]
                pnl_val = (exit_price - float(row_c["Entry"])) * int(row_c["Lots"]) * int(row_c["LotSize"])
                j_df.at[close_idx, "Exit"] = exit_price
                j_df.at[close_idx, "Status"] = "CLOSED"
                j_df.at[close_idx, "PnL"] = round(pnl_val, 2)
                j_df.to_csv(JOURNAL_FILE, index=False)
                st.success(f"ट्रेड बंद! P&L: ₹{pnl_val:,.0f}")
                st.rerun()
    if not j_df.empty:
        st.dataframe(j_df, use_container_width=True, hide_index=True)
        col_dl, col_clr = st.columns(2)
        col_dl.download_button("📥 Download CSV", j_df.to_csv(index=False), "swing_pnl_journal.csv", "text/csv")
        if col_clr.button("🗑️ Reset Journal"):
            os.remove(JOURNAL_FILE)
            st.rerun()
