import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

st.set_page_config(
    page_title="1-3-2 Stock Options Scanner",
    page_icon="📈",
    layout="wide"
)

st.title("📈 1-3-2 Stock Options Scanner")
st.caption("Top 3 NSE F&O opportunities • Monthly expiry • Bullish and bearish setups")

st.warning(
    "Research prototype only. Yahoo Finance data is unofficial and may be delayed or incomplete. "
    "The scanner identifies stock-price setups; it does not yet calculate live option strikes or premiums. "
    "Verify prices and option-chain liquidity with your broker before taking any trade."
)

with st.sidebar:
    st.header("Scan settings")
    universe_mode = st.radio(
        "Stock universe",
        ["Upload F&O symbols CSV", "Enter symbols"]
    )

    symbols = []
    if universe_mode == "Upload F&O symbols CSV":
        uploaded = st.file_uploader("CSV file with a Symbol column", type=["csv"])
        if uploaded is not None:
            universe = pd.read_csv(uploaded)
            symbol_col = next(
                (c for c in universe.columns if c.lower() in ["symbol", "ticker", "stock"]),
                None
            )
            if symbol_col:
                symbols = (
                    universe[symbol_col].dropna().astype(str).str.strip().str.upper().tolist()
                )
            else:
                st.error("CSV must contain a Symbol, Ticker or Stock column.")
    else:
        raw = st.text_area(
            "NSE symbols separated by commas",
            "RELIANCE,HDFCBANK,ICICIBANK,INFY,TCS"
        )
        symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]

    lookback = st.selectbox("Historical data", ["1y", "2y", "5y"], index=1)
    minimum_score = st.slider("Minimum technical score", 50, 95, 75)
    target_pct = st.slider("Minimum stock-price target (%)", 5.0, 10.0, 5.0, 0.5)
    stop_atr = st.slider("Stop-loss distance (ATR multiple)", 1.0, 3.0, 1.5, 0.1)
    scan_button = st.button("Scan Top 3", type="primary", use_container_width=True)

st.subheader("What this app does")
st.markdown(
    """
    - Scans the NSE symbols you provide.
    - Checks weekly and daily trend alignment.
    - Scores bullish and bearish technical setups.
    - Shows up to three qualifying stocks with entry reference, target and stop-loss.
    - Does not force trades when the market does not offer enough strong setups.
    """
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
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False).mean()

def adx_di(df, period=14):
    high = get_series(df, "High")
    low = get_series(df, "Low")
    upward = high.diff()
    downward = -low.diff()

    plus_dm = pd.Series(
        np.where((upward > downward) & (upward > 0), upward, 0.0),
        index=df.index
    )
    minus_dm = pd.Series(
        np.where((downward > upward) & (downward > 0), downward, 0.0),
        index=df.index
    )

    average_tr = atr(df, period).replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / average_tr
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / average_tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx, plus_di, minus_di

@st.cache_data(ttl=900, show_spinner=False)
def download_history(symbol, period):
    ticker = symbol if "." in symbol else symbol + ".NS"
    data = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False
    )
    if data is None or data.empty:
        return None

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(column in data.columns for column in required):
        return None

    data = data[required].dropna().copy()
    if len(data) < 220:
        return None
    return data

@st.cache_data(ttl=900, show_spinner=False)
def download_nifty(period):
    data = yf.download(
        "^NSEI",
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False
    )
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if "Close" not in data:
        return None
    return get_series(data, "Close").dropna()

def analyse_stock(symbol, data, nifty_close, target_percent, stop_multiple):
    close = get_series(data, "Close")
    open_price = get_series(data, "Open")
    volume = get_series(data, "Volume")

    e20 = ema(close, 20)
    e50 = ema(close, 50)
    e200 = ema(close, 200)
    rsi_values = rsi(close)
    atr_values = atr(data)
    adx_values, plus_di, minus_di = adx_di(data)
    volume_average = volume.rolling(20).mean()
    previous_high_20 = get_series(data, "High").shift(1).rolling(20).max()
    previous_low_20 = get_series(data, "Low").shift(1).rolling(20).min()

    valid = pd.concat(
        [close, e20, e50, e200, rsi_values, atr_values, adx_values,
         plus_di, minus_di, volume_average, previous_high_20, previous_low_20],
        axis=1
    ).dropna()

    if len(valid) < 2:
        return None

    latest_date = valid.index[-1]
    price = float(close.loc[latest_date])
    if not np.isfinite(price) or price <= 0:
        return None

    # Weekly analysis uses the last completed weekly candle, not the current partial week.
    weekly = data.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    weekly_close = get_series(weekly, "Close")
    weekly_bull = False
    weekly_bear = False
    if len(weekly_close) >= 55:
        w20 = ema(weekly_close, 20)
        w50 = ema(weekly_close, 50)
        completed = -2
        weekly_bull = (
            weekly_close.iloc[completed] > w20.iloc[completed] >
            w50.iloc[completed]
        )
        weekly_bear = (
            weekly_close.iloc[completed] < w20.iloc[completed] <
            w50.iloc[completed]
        )

    # Relative strength compares the last 20 available sessions for stock and NIFTY.
    relative_strength = 0.0
    if nifty_close is not None and len(nifty_close) >= 21 and len(close.dropna()) >= 21:
        stock_series = close.dropna()
        stock_return = float(stock_series.iloc[-1] / stock_series.iloc[-21] - 1)
        nifty_return = float(nifty_close.iloc[-1] / nifty_close.iloc[-21] - 1)
        relative_strength = stock_return - nifty_return

    row = valid.iloc[-1]
    bullish_score = 0
    bearish_score = 0

    # Daily trend alignment: 25 points.
    bullish_score += 15 if price > row.iloc[1] > row.iloc[2] else (7 if price > row.iloc[1] else 0)
    bearish_score += 15 if price < row.iloc[1] < row.iloc[2] else (7 if price < row.iloc[1] else 0)
    bullish_score += 10 if row.iloc[2] > row.iloc[3] else 0
    bearish_score += 10 if row.iloc[2] < row.iloc[3] else 0

    # Directional strength: 15 points.
    adx_value = float(adx_values.loc[latest_date])
    pdi = float(plus_di.loc[latest_date])
    mdi = float(minus_di.loc[latest_date])
    bullish_score += 15 if adx_value >= 20 and pdi > mdi else 0
    bearish_score += 15 if adx_value >= 20 and mdi > pdi else 0

    # RSI momentum: 10 points.
    rsi_value = float(rsi_values.loc[latest_date])
    bullish_score += 10 if 52 <= rsi_value <= 72 else (5 if 50 < rsi_value < 52 else 0)
    bearish_score += 10 if 28 <= rsi_value <= 48 else (5 if 48 <= rsi_value < 50 else 0)

    # Relative strength: 15 points.
    bullish_score += 15 if relative_strength > 0.02 else (7 if relative_strength > 0 else 0)
    bearish_score += 15 if relative_strength < -0.02 else (7 if relative_strength < 0 else 0)

    # Breakout/breakdown and volume: 20 points.
    high20 = float(previous_high_20.loc[latest_date])
    low20 = float(previous_low_20.loc[latest_date])
    vol_avg = float(volume_average.loc[latest_date])
    latest_volume = float(volume.loc[latest_date])
    volume_ratio = latest_volume / vol_avg if vol_avg > 0 else 0
    today_open = float(open_price.loc[latest_date])

    bullish_score += 10 if price > high20 else (5 if price > today_open and price > float(row.iloc[1]) else 0)
    bearish_score += 10 if price < low20 else (5 if price < today_open and price < float(row.iloc[1]) else 0)
    bullish_score += 10 if volume_ratio >= 1.5 and price > today_open else (5 if volume_ratio >= 1.1 and price > today_open else 0)
    bearish_score += 10 if volume_ratio >= 1.5 and price < today_open else (5 if volume_ratio >= 1.1 and price < today_open else 0)

    # Weekly trend: 15 points.
    bullish_score += 15 if weekly_bull else 0
    bearish_score += 15 if weekly_bear else 0

    direction = "BULLISH" if bullish_score >= bearish_score else "BEARISH"
    score = int(max(bullish_score, bearish_score))
    weekly_confirmed = weekly_bull if direction == "BULLISH" else weekly_bear
    directional_di = pdi > mdi if direction == "BULLISH" else mdi > pdi

    ema20_value = float(ema(close, 20).loc[latest_date])
    extension_pct = abs(price - ema20_value) / ema20_value * 100
    too_extended = extension_pct > 8

    qualified = (
        score >= 55 and weekly_confirmed and directional_di and
        not too_extended and adx_value >= 18
    )

    atr_value = float(atr_values.loc[latest_date])
    if direction == "BULLISH":
        target = price * (1 + target_percent / 100)
        stop = max(0.01, price - stop_multiple * atr_value)
        target_room_warning = high20 > price and high20 < target
    else:
        target = price * (1 - target_percent / 100)
        stop = price + stop_multiple * atr_value
        target_room_warning = low20 < price and low20 > target

    reasons = []
    if weekly_confirmed:
        reasons.append("weekly trend aligned")
    if directional_di and adx_value >= 18:
        reasons.append("directional strength confirmed")
    if direction == "BULLISH" and relative_strength > 0:
        reasons.append("outperforming NIFTY")
    if direction == "BEARISH" and relative_strength < 0:
        reasons.append("underperforming NIFTY")
    if volume_ratio >= 1.1:
        reasons.append("volume above 20-day average")
    if direction == "BULLISH" and price > high20:
        reasons.append("20-day breakout")
    if direction == "BEARISH" and price < low20:
        reasons.append("20-day breakdown")

    return {
        "Symbol": symbol,
        "Direction": direction,
        "Score": score,
        "Entry reference": price,
        "Underlying target": target,
        "Stop-loss": stop,
        "RSI": rsi_value,
        "ADX": adx_value,
        "Relative strength vs NIFTY (%)": relative_strength * 100,
        "Volume vs 20-day average": volume_ratio,
        "Weekly confirmation": weekly_confirmed,
        "Target room warning": target_room_warning,
        "Qualified": qualified,
        "Reason": ", ".join(reasons) if reasons else "Trend/momentum conditions",
        "Data date": str(latest_date.date())
    }

if scan_button:
    if not symbols:
        st.error("Please upload an F&O symbol CSV or enter stock symbols.")
        st.stop()

    symbols = list(dict.fromkeys(symbols))[:250]
    nifty = download_nifty(lookback)
    results = []
    progress = st.progress(0)
    status = st.empty()

    for index, symbol in enumerate(symbols):
        status.write(f"Scanning {symbol} ({index + 1}/{len(symbols)})")
        try:
            history = download_history(symbol, lookback)
            if history is not None:
                result = analyse_stock(
                    symbol, history, nifty, target_pct, stop_atr
                )
                if result is not None:
                    results.append(result)
        except Exception:
            # Skip unavailable or malformed symbols; continue scanning the universe.
            pass
        progress.progress((index + 1) / len(symbols))

    status.empty()
    progress.empty()

    if not results:
        st.error("No usable historical data was returned. Check symbols and data-provider availability.")
        st.stop()

    results_df = pd.DataFrame(results)
    qualified = results_df[
        (results_df["Qualified"]) &
        (results_df["Score"] >= minimum_score)
    ].sort_values("Score", ascending=False)

    top_three = qualified.head(3)

    st.subheader("Top qualifying opportunities")

    if top_three.empty:
        st.info("No stocks currently meet your filters. No trade is the correct result when setups are weak.")
    else:
        for rank, (_, item) in enumerate(top_three.iterrows(), start=1):
            direction_color = "🟢" if item["Direction"] == "BULLISH" else "🔴"
            with st.container(border=True):
                st.markdown(f"### #{rank}  {item['Symbol']}  {direction_color} {item['Direction']}")
                metric1, metric2, metric3, metric4 = st.columns(4)
                metric1.metric("Technical score", f"{item['Score']}/100")
                metric2.metric("Entry reference", f"₹{item['Entry reference']:,.2f}")
                metric3.metric("Underlying target", f"₹{item['Underlying target']:,.2f}")
                metric4.metric("Stop-loss", f"₹{item['Stop-loss']:,.2f}")

                detail1, detail2, detail3 = st.columns(3)
                detail1.metric("RSI", f"{item['RSI']:.1f}")
                detail2.metric("ADX", f"{item['ADX']:.1f}")
                detail3.metric("Relative strength vs NIFTY", f"{item['Relative strength vs NIFTY (%)']:+.2f}%")

                st.write("**Why selected:** " + item["Reason"])
                if item["Target room warning"]:
                    st.warning("Recent 20-day price structure may obstruct the target. Check weekly resistance/support before entry.")
                st.caption(
                    f"Volume / 20-day average: {item['Volume vs 20-day average']:.2f}x  •  "
                    f"Data date: {item['Data date']}"
                )
                st.info(
                    "Entry is the latest available daily close reference, not a live executable quote. "
                    "Wait for your entry trigger and confirm the current price."
                )

    st.subheader("Options execution")
    st.write(
        "Monthly CE/PE strike, premium, Greeks, implied volatility and option stop/target "
        "are intentionally not guessed. These require a connected broker-grade options-chain feed. "
        "The stock scanner above is the underlying-direction shortlist."
    )

    with st.expander("Show scan diagnostics"):
        display_cols = [
            "Symbol", "Direction", "Score", "Entry reference", "Underlying target",
            "Stop-loss", "RSI", "ADX", "Relative strength vs NIFTY (%)",
            "Volume vs 20-day average", "Weekly confirmation", "Qualified",
            "Reason", "Data date"
        ]
        st.dataframe(
            results_df[display_cols].sort_values("Score", ascending=False),
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "Download scan results CSV",
            results_df.to_csv(index=False).encode("utf-8"),
            "132_stock_scan_results.csv",
            "text/csv"
        )

st.caption(
    "Scoring is a ranking heuristic, not a probability of profit. Historical results, "
    "live broker data, option Greeks, contract lot sizes, expiry calendars, costs and "
    "out-of-sample backtesting are required before production trading use."
)
