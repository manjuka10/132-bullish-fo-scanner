import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(
    page_title="1-3-2 Stock Options Scanner",
    page_icon="📈",
    layout="wide"
)

TZ = ZoneInfo("Asia/Kolkata")

st.title("📈 1-3-2 Stock Options Scanner")
st.caption("Top 3 NSE F&O stock opportunities • Monthly expiry • Bullish and bearish")

# Keep the latest completed scan visible after Streamlit reruns.
if "scan_results" not in st.session_state:
    st.session_state.scan_results = None
if "last_updated" not in st.session_state:
    st.session_state.last_updated = None
if "scan_errors" not in st.session_state:
    st.session_state.scan_errors = []

with st.sidebar:
    st.header("Scan settings")
    universe_mode = st.radio("Stock universe", ["Upload F&O symbols CSV", "Enter symbols"])

    symbols = []
    if universe_mode == "Upload F&O symbols CSV":
        uploaded = st.file_uploader("CSV with a Symbol column", type=["csv"])
        if uploaded is not None:
            try:
                universe = pd.read_csv(uploaded)
                symbol_col = next(
                    (c for c in universe.columns if c.lower() in ["symbol", "ticker", "stock"]),
                    None
                )
                if symbol_col:
                    symbols = universe[symbol_col].dropna().astype(str).str.strip().str.upper().tolist()
                else:
                    st.error("CSV must contain a Symbol, Ticker or Stock column.")
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
    else:
        raw = st.text_area(
            "NSE symbols separated by commas",
            "RELIANCE,HDFCBANK,ICICIBANK,INFY,TCS"
        )
        symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]

    lookback = st.selectbox("Historical data", ["2y", "5y", "1y"], index=0)
    minimum_score = st.slider("Minimum technical score", 50, 95, 75)
    target_pct = st.slider("Minimum stock-price target (%)", 5.0, 10.0, 5.0, 0.5)
    stop_atr = st.slider("Stop-loss distance (ATR multiple)", 1.0, 3.0, 1.5, 0.1)

st.markdown("### Market scan")
left, right = st.columns([1, 2])
with left:
    refresh_clicked = st.button("🔄 Refresh scan now", type="primary", use_container_width=True)
with right:
    if st.session_state.last_updated:
        st.success(
            "Last updated: " +
            st.session_state.last_updated.strftime("%d %b %Y, %I:%M:%S %p IST")
        )
    else:
        st.info("Last updated: Not scanned yet")

st.caption(
    "Choose or upload your NSE F&O universe in the sidebar, then tap Refresh scan now. "
    "The results remain visible until the next refresh."
)

def get_series(df, name):
    x = df[name]
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, 0]
    return x.astype(float)

def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def atr(df, period=14):
    high = get_series(df, "High")
    low = get_series(df, "Low")
    close = get_series(df, "Close")
    previous_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()

def adx_di(df, period=14):
    high = get_series(df, "High")
    low = get_series(df, "Low")
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    avg_tr = atr(df, period).replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / avg_tr
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / avg_tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False).mean(), plus_di, minus_di

@st.cache_data(ttl=300, show_spinner=False)
def download_history(symbol, period):
    ticker = symbol if "." in symbol else symbol + ".NS"
    data = yf.download(
        ticker, period=period, interval="1d", auto_adjust=True,
        progress=False, threads=False
    )
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in data.columns for c in required):
        return None
    data = data[required].dropna().copy()
    return data if len(data) >= 220 else None

@st.cache_data(ttl=300, show_spinner=False)
def download_nifty(period):
    data = yf.download(
        "^NSEI", period=period, interval="1d", auto_adjust=True,
        progress=False, threads=False
    )
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return get_series(data, "Close").dropna() if "Close" in data else None

def analyse_stock(symbol, data, nifty_close, target_percent, stop_multiple):
    close = get_series(data, "Close")
    opn = get_series(data, "Open")
    volume = get_series(data, "Volume")
    high = get_series(data, "High")
    low = get_series(data, "Low")

    e20, e50, e200 = ema(close, 20), ema(close, 50), ema(close, 200)
    rsi_v, atr_v = rsi(close), atr(data)
    adx_v, plus_di, minus_di = adx_di(data)
    vol_avg = volume.rolling(20).mean()
    high20, low20 = high.shift(1).rolling(20).max(), low.shift(1).rolling(20).min()

    combined = pd.concat(
        [close, e20, e50, e200, rsi_v, atr_v, adx_v, plus_di, minus_di,
         vol_avg, high20, low20],
        axis=1
    ).dropna()
    if len(combined) < 2:
        return None

    dt = combined.index[-1]
    price = float(close.loc[dt])
    row = combined.iloc[-1]

    weekly = data.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    wc = get_series(weekly, "Close")
    weekly_bull = weekly_bear = False
    if len(wc) >= 55:
        w20, w50 = ema(wc, 20), ema(wc, 50)
        # Previous completed week avoids a partial current week.
        weekly_bull = wc.iloc[-2] > w20.iloc[-2] > w50.iloc[-2]
        weekly_bear = wc.iloc[-2] < w20.iloc[-2] < w50.iloc[-2]

    rel = 0.0
    if nifty_close is not None and len(nifty_close) >= 21 and len(close.dropna()) >= 21:
        sc = close.dropna()
        rel = float(sc.iloc[-1] / sc.iloc[-21] - nifty_close.iloc[-1] / nifty_close.iloc[-21])

    # Combined columns are in this fixed order:
    # Close, EMA20, EMA50, EMA200, RSI, ATR, ADX, +DI, -DI, VolAvg, High20, Low20
    ema20_v, ema50_v, ema200_v = float(row.iloc[1]), float(row.iloc[2]), float(row.iloc[3])
    rsi_value, atr_value, adx_value = float(row.iloc[4]), float(row.iloc[5]), float(row.iloc[6])
    pdi, mdi = float(row.iloc[7]), float(row.iloc[8])
    volume_average = float(row.iloc[9])
    prior_high, prior_low = float(row.iloc[10]), float(row.iloc[11])
    vol_ratio = float(volume.loc[dt] / volume_average) if volume_average > 0 else 0
    open_value = float(opn.loc[dt])

    bull = bear = 0
    bull += 15 if price > ema20_v > ema50_v else (7 if price > ema20_v else 0)
    bear += 15 if price < ema20_v < ema50_v else (7 if price < ema20_v else 0)
    bull += 10 if ema50_v > ema200_v else 0
    bear += 10 if ema50_v < ema200_v else 0
    bull += 15 if adx_value >= 20 and pdi > mdi else 0
    bear += 15 if adx_value >= 20 and mdi > pdi else 0
    bull += 10 if 52 <= rsi_value <= 72 else (5 if 50 < rsi_value < 52 else 0)
    bear += 10 if 28 <= rsi_value <= 48 else (5 if 48 <= rsi_value < 50 else 0)
    bull += 15 if rel > 0.02 else (7 if rel > 0 else 0)
    bear += 15 if rel < -0.02 else (7 if rel < 0 else 0)
    bull += 10 if price > prior_high else (5 if price > open_value and price > ema20_v else 0)
    bear += 10 if price < prior_low else (5 if price < open_value and price < ema20_v else 0)
    bull += 10 if vol_ratio >= 1.5 and price > open_value else (5 if vol_ratio >= 1.1 and price > open_value else 0)
    bear += 10 if vol_ratio >= 1.5 and price < open_value else (5 if vol_ratio >= 1.1 and price < open_value else 0)
    bull += 15 if weekly_bull else 0
    bear += 15 if weekly_bear else 0

    direction = "BULLISH" if bull >= bear else "BEARISH"
    score = max(bull, bear)
    weekly_ok = weekly_bull if direction == "BULLISH" else weekly_bear
    di_ok = pdi > mdi if direction == "BULLISH" else mdi > pdi
    extension = abs(price - ema20_v) / ema20_v * 100
    qualified = score >= 55 and weekly_ok and di_ok and not (extension > 8) and adx_value >= 18

    if direction == "BULLISH":
        target = price * (1 + target_percent / 100)
        stop = max(0.01, price - stop_multiple * atr_value)
        obstacle = prior_high > price and prior_high < target
    else:
        target = price * (1 - target_percent / 100)
        stop = price + stop_multiple * atr_value
        obstacle = prior_low < price and prior_low > target

    reasons = []
    if weekly_ok: reasons.append("weekly trend aligned")
    if di_ok and adx_value >= 18: reasons.append("directional strength confirmed")
    if (direction == "BULLISH" and rel > 0) or (direction == "BEARISH" and rel < 0):
        reasons.append("relative strength supports direction")
    if vol_ratio >= 1.1: reasons.append("volume above 20-day average")
    if (direction == "BULLISH" and price > prior_high) or (direction == "BEARISH" and price < prior_low):
        reasons.append("20-day breakout/breakdown")

    return {
        "Symbol": symbol, "Direction": direction, "Score": int(score),
        "Entry": price, "Target": target, "Stop-loss": stop,
        "RSI": rsi_value, "ADX": adx_value, "Relative strength (%)": rel * 100,
        "Volume ratio": vol_ratio, "Qualified": qualified,
        "Obstacle warning": obstacle, "Reason": ", ".join(reasons) or "Trend and momentum conditions",
        "Data date": str(dt.date())
    }

def run_scan(stock_symbols, period, min_score, target, stop_mult):
    nifty = download_nifty(period)
    output, errors = [], []
    progress = st.progress(0)
    status = st.empty()
    for i, symbol in enumerate(stock_symbols):
        status.write(f"Refreshing {symbol} ({i + 1}/{len(stock_symbols)})")
        try:
            history = download_history(symbol, period)
            if history is None:
                errors.append(f"{symbol}: no usable price history")
            else:
                result = analyse_stock(symbol, history, nifty, target, stop_mult)
                if result:
                    output.append(result)
                else:
                    errors.append(f"{symbol}: insufficient indicator history")
        except Exception as exc:
            errors.append(f"{symbol}: {str(exc)[:120]}")
        progress.progress((i + 1) / len(stock_symbols))
    status.empty()
    progress.empty()

    df = pd.DataFrame(output)
    if not df.empty:
        df = df[(df["Qualified"]) & (df["Score"] >= min_score)]
        df = df.sort_values("Score", ascending=False).head(3).reset_index(drop=True)
    return df, errors

if refresh_clicked:
    clean_symbols = list(dict.fromkeys(symbols))
    if not clean_symbols:
        st.error("First upload your NSE F&O symbols CSV or enter stock symbols in the sidebar.")
    else:
        with st.spinner("Refreshing market data and scanning your stocks..."):
            fresh_results, fresh_errors = run_scan(
                clean_symbols, lookback, minimum_score, target_pct, stop_atr
            )
        st.session_state.scan_results = fresh_results
        st.session_state.scan_errors = fresh_errors
        st.session_state.last_updated = datetime.now(TZ)

if st.session_state.scan_results is not None:
    st.markdown("## Top qualifying stocks")
    if st.session_state.last_updated:
        st.caption(
            "Last updated: " +
            st.session_state.last_updated.strftime("%d %b %Y • %I:%M:%S %p IST")
        )

    results = st.session_state.scan_results
    if results.empty:
        st.info("No stocks passed the filters in the latest scan. No trade is better than a weak trade.")
    else:
        for rank, (_, item) in enumerate(results.iterrows(), start=1):
            marker = "🟢" if item["Direction"] == "BULLISH" else "🔴"
            with st.container(border=True):
                st.markdown(f"### #{rank}  {item['Symbol']}  {marker} {item['Direction']}")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Technical score", f"{item['Score']}/100")
                c2.metric("Entry reference", f"₹{item['Entry']:,.2f}")
                c3.metric("Target (underlying)", f"₹{item['Target']:,.2f}")
                c4.metric("Stop-loss", f"₹{item['Stop-loss']:,.2f}")
                a, b, c = st.columns(3)
                a.metric("RSI", f"{item['RSI']:.1f}")
                b.metric("ADX", f"{item['ADX']:.1f}")
                c.metric("Relative strength", f"{item['Relative strength (%)']:+.2f}%")
                st.write("**Reason:** " + item["Reason"])
                if item["Obstacle warning"]:
                    st.warning("A nearby 20-day price level may obstruct the 5% target. Check higher-timeframe levels.")
                st.caption(f"Price data date: {item['Data date']}")
                st.info(
                    "Entry is the latest available daily close, not a live order price. "
                    "Confirm the trigger and current quote before trading."
                )

    if st.session_state.scan_errors:
        with st.expander(f"Data issues ({len(st.session_state.scan_errors)})"):
            st.write("Some symbols could not be scanned:")
            for issue in st.session_state.scan_errors[:50]:
                st.write("• " + issue)

    st.download_button(
        "Download latest results CSV",
        results.to_csv(index=False).encode("utf-8"),
        "132_top3_results.csv",
        "text/csv",
        disabled=results.empty
    )
else:
    st.info("No scan has been run yet. Select your F&O universe and tap **Refresh scan now**.")

st.caption(
    "The score is a technical ranking, not a probability of profit. This version scans underlying "
    "stock prices only. Live monthly CE/PE strike and premium selection needs a broker options-chain API."
)
