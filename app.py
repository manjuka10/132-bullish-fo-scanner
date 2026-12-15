
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import date, timedelta
from io import StringIO

st.set_page_config(page_title="1-3-2 Options Trade Finder", page_icon="📈", layout="wide")

st.title("📈 1-3-2 Options Trade Finder")
st.caption("NSE F&O stock scanner • Monthly expiry workflow • Top 3 candidates • Research tool, not trade advice")

st.warning(
    "Data limitation: Yahoo Finance data is unofficial and may be delayed, incomplete or adjusted. "
    "Do not place trades from this prototype without checking live prices, NSE/broker option-chain data, "
    "contract specifications, expiry, liquidity and execution costs. The app does not guarantee a 5% move."
)

with st.sidebar:
    st.header("Scanner settings")
    universe_mode = st.radio("Stock universe", ["Upload F&O universe CSV", "Enter symbols manually"])
    if universe_mode == "Upload F&O universe CSV":
        universe_file = st.file_uploader("CSV with a Symbol column (e.g. RELIANCE)", type=["csv"])
        symbols = []
        if universe_file:
            u = pd.read_csv(universe_file)
            col = next((c for c in u.columns if c.lower() in ["symbol", "ticker", "stock"]), None)
            if col:
                symbols = u[col].dropna().astype(str).str.strip().str.upper().tolist()
            else:
                st.error("CSV needs a Symbol, Ticker or Stock column.")
    else:
        raw_symbols = st.text_area("NSE symbols, comma separated", "RELIANCE,HDFCBANK,ICICIBANK,INFY,TCS")
        symbols = [x.strip().upper() for x in raw_symbols.split(",") if x.strip()]

    period = st.selectbox("Historical lookback", ["1y", "2y", "5y"], index=1)
    interval = st.selectbox("Signal timeframe", ["1d"], index=0)
    min_score = st.slider("Minimum setup score", 50, 95, 75)
    target_pct = st.slider("Minimum underlying target (%)", 5.0, 12.0, 5.0, 0.5)
    atr_stop_mult = st.slider("Stop-loss distance (ATR multiple)", 1.0, 3.0, 1.5, 0.1)
    max_results = 3
    run_scan = st.button("🔍 Scan top 3 stocks", type="primary", use_container_width=True)

st.subheader("How ranking works")
st.write(
    "The scanner combines trend alignment, momentum, directional strength, relative strength, "
    "volume confirmation and proximity to a valid breakout. It ranks bullish and bearish candidates "
    "separately, then returns the strongest qualifying setups. A score is a ranking score, not a "
    "statistical probability of profit."
)

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100/(1+rs)

def atr(df, n=14):
    prev = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev).abs(),
        (df["Low"] - prev).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def adx_di(df, n=14):
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    plus_di = 100 * plus_dm.ewm(alpha=1/n, adjust=False).mean() / a.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/n, adjust=False).mean() / a.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/n, adjust=False).mean()
    return adx, plus_di, minus_di

def download_symbol(sym, period):
    ticker = sym if "." in sym else sym + ".NS"
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False, threads=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in needed):
        return None
    df = df[needed].dropna().copy()
    if len(df) < 220:
        return None
    return df

def analyse(sym, df, target_pct, stop_mult):
    d = df.copy()
    c = d["Close"]
    d["EMA20"] = ema(c, 20)
    d["EMA50"] = ema(c, 50)
    d["EMA200"] = ema(c, 200)
    d["RSI"] = rsi(c)
    d["ATR"] = atr(d)
    d["ADX"], d["PLUS_DI"], d["MINUS_DI"] = adx_di(d)
    d["VOL20"] = d["Volume"].rolling(20).mean()
    d["HIGH20"] = d["High"].shift(1).rolling(20).max()
    d["LOW20"] = d["Low"].shift(1).rolling(20).min()
    d = d.dropna()
    if d.empty:
        return None
    x = d.iloc[-1]
    prev = d.iloc[-2]
    price = float(x["Close"])
    if not np.isfinite(price) or price <= 0:
        return None

    # Weekly trend uses completed weekly bars, avoiding use of the current partial week.
    w = df.resample("W-FRI").agg({"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}).dropna()
    weekly_ok = False
    weekly_bear = False
    if len(w) >= 45:
        w20, w50 = ema(w["Close"], 20).iloc[-2], ema(w["Close"], 50).iloc[-2]
        wc = float(w["Close"].iloc[-2])
        weekly_ok = wc > w20 and w20 > w50
        weekly_bear = wc < w20 and w20 < w50

    # NIFTY relative strength: compare 20-session stock return with NIFTY 20-session return.
    rel = 0.0
    try:
        nifty = yf.download("^NSEI", period="6mo", interval="1d", auto_adjust=False, progress=False)
        if isinstance(nifty.columns, pd.MultiIndex):
            nifty.columns = nifty.columns.get_level_values(0)
        if "Close" in nifty and len(nifty) >= 25:
            nc = nifty["Close"].dropna()
            sc = c.dropna()
            stock_ret = float(sc.iloc[-1] / sc.iloc[-21] - 1)
            nifty_ret = float(nc.iloc[-1] / nc.iloc[-21] - 1)
            rel = stock_ret - nifty_ret
    except Exception:
        rel = 0.0

    bull = 0
    bear = 0
    bull += 15 if price > x["EMA20"] > x["EMA50"] else (7 if price > x["EMA20"] else 0)
    bear += 15 if price < x["EMA20"] < x["EMA50"] else (7 if price < x["EMA20"] else 0)
    bull += 10 if x["EMA50"] > x["EMA200"] else 0
    bear += 10 if x["EMA50"] < x["EMA200"] else 0
    bull += 10 if x["ADX"] >= 20 and x["PLUS_DI"] > x["MINUS_DI"] else 0
    bear += 10 if x["ADX"] >= 20 and x["MINUS_DI"] > x["PLUS_DI"] else 0
    bull += 10 if 52 <= x["RSI"] <= 72 else (5 if 50 < x["RSI"] < 52 else 0)
    bear += 10 if 28 <= x["RSI"] <= 48 else (5 if 48 <= x["RSI"] < 50 else 0)
    bull += 10 if rel > 0.02 else (5 if rel > 0 else 0)
    bear += 10 if rel < -0.02 else (5 if rel < 0 else 0)
    bull += 10 if x["Close"] > x["HIGH20"] else (5 if x["Close"] > prev["Close"] and x["Close"] > x["EMA20"] else 0)
    bear += 10 if x["Close"] < x["LOW20"] else (5 if x["Close"] < prev["Close"] and x["Close"] < x["EMA20"] else 0)
    vol_ratio = float(x["Volume"] / x["VOL20"]) if x["VOL20"] and x["VOL20"] > 0 else 0
    bull += 10 if vol_ratio >= 1.5 and x["Close"] > x["Open"] else (5 if vol_ratio >= 1.1 and x["Close"] > x["Open"] else 0)
    bear += 10 if vol_ratio >= 1.5 and x["Close"] < x["Open"] else (5 if vol_ratio >= 1.1 and x["Close"] < x["Open"] else 0)
    bull += 10 if weekly_ok else 0
    bear += 10 if weekly_bear else 0
    bull = min(100, bull)
    bear = min(100, bear)

    direction = "BULLISH" if bull >= bear else "BEARISH"
    score = bull if direction == "BULLISH" else bear
    if direction == "BULLISH":
        entry = price
        target = entry * (1 + target_pct/100)
        stop = max(0.01, entry - stop_mult * float(x["ATR"]))
        room = float(x["HIGH20"])
        if room > entry and room < target:
            # target still represents required move; mark resistance warning separately
            resistance_warning = True
        else:
            resistance_warning = False
    else:
        entry = price
        target = entry * (1 - target_pct/100)
        stop = entry + stop_mult * float(x["ATR"])
        room = float(x["LOW20"])
        resistance_warning = False

    # Require score, weekly alignment, directional DI and no excessively extended price.
    extension = abs(price - float(x["EMA20"])) / float(x["EMA20"]) * 100
    extended = extension > 8
    trend_confirmed = weekly_ok if direction == "BULLISH" else weekly_bear
    di_confirmed = (x["PLUS_DI"] > x["MINUS_DI"]) if direction == "BULLISH" else (x["MINUS_DI"] > x["PLUS_DI"])
    valid = score >= 55 and trend_confirmed and di_confirmed and not extended
    return {
        "Symbol": sym, "Direction": direction, "Score": int(score),
        "Spot": round(price, 2), "Entry": round(entry, 2),
        "Target (5%+)": round(target, 2), "Stop": round(stop, 2),
        "RSI": round(float(x["RSI"]), 1), "ADX": round(float(x["ADX"]), 1),
        "Rel.Strength vs NIFTY": round(rel*100, 2),
        "Volume / 20D avg": round(vol_ratio, 2),
        "EMA20 extension %": round(extension, 2),
        "Weekly trend confirmed": trend_confirmed,
        "Resistance warning": resistance_warning,
        "Qualified": valid,
        "Last data date": str(d.index[-1].date())
    }

def pct_fmt(v):
    return f"{v:+.2f}%"

if run_scan:
    if not symbols:
        st.error("Upload a universe CSV or enter at least one NSE symbol.")
        st.stop()
    symbols = list(dict.fromkeys(symbols))[:250]
    results = []
    progress = st.progress(0)
    status = st.empty()
    for i, sym in enumerate(symbols):
        status.write(f"Scanning {sym} ({i+1}/{len(symbols)})")
        try:
            hist = download_symbol(sym, period)
            if hist is not None:
                r = analyse(sym, hist, target_pct, atr_stop_mult)
                if r:
                    results.append(r)
        except Exception as e:
            pass
        progress.progress((i+1)/len(symbols))
    status.empty()
    progress.empty()

    if not results:
        st.error("No usable data returned. Check symbols, internet access and data provider availability.")
        st.stop()

    all_df = pd.DataFrame(results)
    qualified = all_df[all_df["Qualified"]].copy()
    qualified = qualified.sort_values("Score", ascending=False)
    top = qualified.head(max_results)

    st.subheader("Top qualifying opportunities")
    if top.empty:
        st.info("No stocks passed the filters today. Do not force a trade. Review the universe or wait for better setups.")
    else:
        for _, row in top.iterrows():
            color = "green" if row["Direction"] == "BULLISH" else "red"
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Stock", row["Symbol"])
                c2.metric("Direction", row["Direction"])
                c3.metric("Technical score", f'{row["Score"]}/100')
                c4.metric("Spot entry reference", f'₹{row["Entry"]:,.2f}')
                a, b, c = st.columns(3)
                a.metric("Underlying target", f'₹{row["Target (5%+)"]:,.2f}')
                b.metric("Underlying stop", f'₹{row["Stop"]:,.2f}')
                c.metric("RSI / ADX", f'{row["RSI"]} / {row["ADX"]}')
                st.caption(
                    f'Relative strength vs NIFTY: {row["Rel.Strength vs NIFTY"]:+.2f}% | '
                    f'Volume ratio: {row["Volume / 20D avg"]:.2f}x | '
                    f'EMA20 extension: {row["EMA20 extension %"]:.2f}% | '
                    f'Data date: {row["Last data date"]}'
                )
                if row["Resistance warning"]:
                    st.warning("Potential 20-day resistance lies between entry and the 5% target. Check weekly levels manually.")
                st.info("Entry shown is the latest daily close reference, not a live executable order. Use a confirmed trigger and verify current market price.")

    st.subheader("Full scan results")
    st.dataframe(all_df.sort_values("Score", ascending=False), use_container_width=True, hide_index=True)
    st.download_button("Download scan CSV", all_df.to_csv(index=False).encode("utf-8"),
                       "132_scan_results.csv", "text/csv")

st.divider()
st.header("1-3-2 payoff builder")
st.write(
    "The exact legs of your 1-3-2 structure have not yet been confirmed. "
    "This builder therefore lets you enter the legs instead of silently assuming a structure. "
    "Use one row per option leg; quantity is the total number of contracts/lots or units as appropriate."
)

with st.expander("Configure option legs", expanded=True):
    st.caption("Enter premium per share/unit and quantity. Positive quantity = BUY; negative quantity = SELL.")
    default_legs = pd.DataFrame([
        {"Leg": "Leg 1", "Type": "CE", "Strike": 0.0, "Expiry": "Monthly", "Qty (+buy/-sell)": 1, "Entry premium": 0.0},
        {"Leg": "Leg 2", "Type": "CE", "Strike": 0.0, "Expiry": "Monthly", "Qty (+buy/-sell)": -3, "Entry premium": 0.0},
        {"Leg": "Leg 3", "Type": "CE", "Strike": 0.0, "Expiry": "Monthly", "Qty (+buy/-sell)": 2, "Entry premium": 0.0},
    ])
    legs = st.data_editor(default_legs, num_rows="fixed", use_container_width=True, key="legs_editor")
    lot_size = st.number_input("Contract lot size (units per lot)", min_value=1, value=1, step=1)
    brokerage_cost = st.number_input("Estimated total costs (₹)", min_value=0.0, value=0.0, step=10.0)
    spot_entry = st.number_input("Underlying spot entry (₹)", min_value=0.0, value=0.0, step=1.0)
    spot_target_pct = st.number_input("Underlying target movement (%)", min_value=5.0, value=5.0, step=0.5)
    st.caption("This payoff builder calculates entry debit/credit only. Expiry payoff needs correct contract multipliers and settlement assumptions; it is not an option-pricing model.")

    if st.button("Calculate 1-3-2 initial position cashflow"):
        valid_legs = legs.copy()
        valid_legs = valid_legs[(valid_legs["Strike"] > 0) & (valid_legs["Entry premium"] >= 0)]
        if len(valid_legs) != 3:
            st.error("Enter valid positive strike prices and option premiums for all three legs.")
        else:
            valid_legs["Cashflow ₹"] = -valid_legs["Qty (+buy/-sell)"] * valid_legs["Entry premium"] * lot_size
            net = valid_legs["Cashflow ₹"].sum() - brokerage_cost
            st.metric("Net initial cashflow (positive = credit)", f"₹{net:,.2f}")
            st.dataframe(valid_legs, use_container_width=True, hide_index=True)
            if spot_entry > 0:
                move = spot_entry * spot_target_pct / 100
                st.write(f"Underlying target reference: ₹{spot_entry + move:,.2f} bullish / ₹{spot_entry - move:,.2f} bearish.")

st.divider()
st.header("Required data for production accuracy")
st.markdown("""
This prototype is deliberately transparent about its limits. For a dependable live system, connect:
1. **Broker/NSE-authorised historical OHLCV feed** for daily and intraday candles.
2. **Historical option-chain and contract data** for each monthly expiry, including bid/ask, volume, OI and IV.
3. **Corporate actions and event calendar**.
4. **Actual brokerage, taxes and slippage**.
5. **Point-in-time F&O universe** for unbiased historical backtests.

Yahoo Finance is used only as a convenient prototype data source. It is not a substitute for broker-grade NSE data.
""")
st.caption("No auto-orders are placed. Paper-trade and validate out-of-sample before risking capital.")
