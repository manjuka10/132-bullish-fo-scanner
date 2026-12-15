import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests, re, io, zipfile
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(page_title="1-3-2 Trade Finder", page_icon="📈", layout="wide")
IST = ZoneInfo("Asia/Kolkata")

st.title("📈 1-3-2 Trade Finder")
st.caption("Top 3 NSE F&O stock setups • 10% underlying target • Monthly options workflow • Bullish and bearish")
st.warning("Research scanner only. During NSE market hours, signals use the latest completed Yahoo Finance 5-minute price; after market hours, signals use the latest daily closing price. Yahoo data may be delayed or incomplete. Targets refer to the underlying share price; options-chain and strike selection remain separate.")

@st.cache_data(ttl=1800, show_spinner=False)
def load_universe():
    """
    Build the F&O stock universe only from official NSE files.
    1) Try the NSE MII contract master.
    2) If its schema cannot be parsed, use the official NSE UDiFF daily F&O bhavcopy.
    No manually maintained symbols or third-party stock list is used.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
        "Accept": "text/csv,application/gzip,application/zip,application/octet-stream,*/*",
        "Referer": "https://www.nseindia.com/all-reports-derivatives"
    }
    session = requests.Session()
    session.headers.update(headers)
    today = datetime.now(IST).date()
    errors = []

    def normalise_columns(frame):
        frame.columns = [str(c).strip() for c in frame.columns]
        return {
            re.sub(r"[^a-z0-9]", "", c.lower()): c
            for c in frame.columns
        }

    def get_col(cols, candidates):
        return next((cols[k] for k in candidates if k in cols), None)

    # First choice: official MII F&O contract master.
    for days_back in range(0, 15):
        file_date = today - pd.Timedelta(days=days_back)
        date_tag = file_date.strftime("%d%m%Y")
        url = f"https://nsearchives.nseindia.com/content/fo/NSE_FO_contract_{date_tag}.csv.gz"
        try:
            response = session.get(url, timeout=25)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            if not response.content:
                continue

            try:
                frame = pd.read_csv(io.BytesIO(response.content), compression="gzip", low_memory=False)
            except Exception:
                frame = pd.read_csv(io.BytesIO(response.content), low_memory=False)

            cols = normalise_columns(frame)
            sym_col = get_col(cols, ["tckrsymb", "symbol", "underlying", "undrlyg", "underlyingsymbol"])
            type_col = get_col(cols, ["fininstrmtp", "fininstrmtyp", "instrument", "instrumenttype", "instrumenttyp", "insttype"])

            if sym_col and type_col:
                instrument = frame[type_col].astype(str).str.upper().str.strip()
                # UDiFF stock derivative codes: STF = stock future, STO = stock option.
                # Legacy codes are included for older MII file revisions.
                stock_codes = {"STF", "STO", "FUTSTK", "OPTSTK", "STOCK FUTURE", "STOCK FUTURES", "STOCK OPTION"}
                mask = instrument.isin(stock_codes)
                symbols = sorted({
                    x for x in frame.loc[mask, sym_col].dropna().astype(str).str.strip().str.upper()
                    if re.fullmatch(r"[A-Z0-9&-]{2,25}", x)
                })
                if len(symbols) >= 30:
                    return symbols, f"NSE official MII F&O contract master • {file_date.strftime('%d-%b-%Y')}"
                errors.append(f"MII {date_tag}: recognised columns {sym_col}/{type_col}, but no stock rows matched; values={sorted(instrument.dropna().unique().tolist())[:20]}")
            else:
                errors.append(f"MII {date_tag}: columns not recognised: {list(frame.columns[:20])}")
        except Exception as exc:
            errors.append(f"MII {date_tag}: {str(exc)[:120]}")

    # Second official NSE source: UDiFF F&O bhavcopy.
    # It explicitly identifies stock derivatives as STO (stock options) and STF (stock futures),
    # and the underlying ticker in TckrSymb.
    for days_back in range(0, 15):
        file_date = today - pd.Timedelta(days=days_back)
        date_tag = file_date.strftime("%Y%m%d")
        url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{date_tag}_F_0000.csv.zip"
        try:
            response = session.get(url, timeout=30)
            if response.status_code == 404:
                continue
            response.raise_for_status()
            if not response.content:
                continue

            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
                if not csv_names:
                    errors.append(f"Bhavcopy {date_tag}: ZIP contains no CSV")
                    continue
                with archive.open(csv_names[0]) as csv_file:
                    frame = pd.read_csv(csv_file, low_memory=False)

            cols = normalise_columns(frame)
            sym_col = get_col(cols, ["tckrsymb", "symbol", "underlying"])
            type_col = get_col(cols, ["fininstrmtp", "instrumenttype", "instrument"])
            if not sym_col or not type_col:
                errors.append(f"Bhavcopy {date_tag}: UDiFF columns not found: {list(frame.columns[:20])}")
                continue

            instrument = frame[type_col].astype(str).str.upper().str.strip()
            mask = instrument.isin({"STF", "STO", "FUTSTK", "OPTSTK"})
            symbols = sorted({
                x for x in frame.loc[mask, sym_col].dropna().astype(str).str.strip().str.upper()
                if re.fullmatch(r"[A-Z0-9&-]{2,25}", x)
            })
            if len(symbols) >= 30:
                return symbols, f"NSE official UDiFF F&O bhavcopy • {file_date.strftime('%d-%b-%Y')}"

            errors.append(f"Bhavcopy {date_tag}: parsed {len(symbols)} stock underlyings; instrument values={sorted(instrument.dropna().unique().tolist())[:20]}")
        except Exception as exc:
            errors.append(f"Bhavcopy {date_tag}: {str(exc)[:120]}")

    detail = errors[-1] if errors else "No recent NSE contract master or UDiFF bhavcopy was available."
    return [], f"NSE official F&O sources unavailable or schema changed. {detail}"

@st.cache_data(ttl=900, show_spinner=False)
def get_prices(symbols):
    tickers = [s + ".NS" for s in symbols]
    raw = yf.download(tickers=tickers, period="2y", interval="1d", auto_adjust=True, group_by="ticker", progress=False, threads=True)
    out = {}
    if raw is None or raw.empty: return out
    if isinstance(raw.columns, pd.MultiIndex):
        levels = set(raw.columns.get_level_values(0))
        for sym in symbols:
            key = sym + ".NS"
            if key in levels:
                one = raw[key].copy()
                cols = ["Open","High","Low","Close","Volume"]
                if all(c in one.columns for c in cols):
                    one = one[cols].dropna()
                    if len(one) >= 220: out[sym] = one
    elif len(symbols) == 1:
        cols = ["Open","High","Low","Close","Volume"]
        if all(c in raw.columns for c in cols) and len(raw.dropna()) >= 220:
            out[symbols[0]] = raw[cols].dropna()
    return out

@st.cache_data(ttl=900, show_spinner=False)
def get_nifty():
    d = yf.download("^NSEI", period="2y", interval="1d", auto_adjust=True, progress=False)
    if d is None or d.empty: return None
    if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
    if "Close" not in d: return None
    x = d["Close"]
    if isinstance(x, pd.DataFrame): x = x.iloc[:,0]
    return x.dropna()

def ema(s,n): return s.ewm(span=n,adjust=False).mean()
def rsi(s,n=14):
    d=s.diff(); up=d.clip(lower=0).ewm(alpha=1/n,adjust=False).mean()
    dn=(-d.clip(upper=0)).ewm(alpha=1/n,adjust=False).mean()
    rs=up/dn.replace(0,np.nan)
    return 100-100/(1+rs)
def atr(df,n=14):
    pc=df["Close"].shift(1)
    tr=pd.concat([df["High"]-df["Low"],(df["High"]-pc).abs(),(df["Low"]-pc).abs()],axis=1).max(axis=1)
    return tr.ewm(alpha=1/n,adjust=False).mean()
def adx_di(df,n=14):
    up=df["High"].diff(); dn=-df["Low"].diff()
    pdm=pd.Series(np.where((up>dn)&(up>0),up,0.0),index=df.index)
    mdm=pd.Series(np.where((dn>up)&(dn>0),dn,0.0),index=df.index)
    av=atr(df,n).replace(0,np.nan)
    p=100*pdm.ewm(alpha=1/n,adjust=False).mean()/av
    m=100*mdm.ewm(alpha=1/n,adjust=False).mean()/av
    dx=100*(p-m).abs()/(p+m).replace(0,np.nan)
    return dx.ewm(alpha=1/n,adjust=False).mean(),p,m


@st.cache_data(ttl=60, show_spinner=False)
def get_intraday_5m(symbol):
    """Fetch recent 5-minute Yahoo candles for one NSE ticker."""
    data = yf.download(
        symbol + ".NS", period="5d", interval="5m", auto_adjust=True,
        progress=False, threads=False, prepost=False
    )
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in data.columns for c in required):
        return None
    data = data[required].dropna().copy()
    # Ignore the currently-forming candle.
    data = data.iloc[:-1]
    return data if len(data) >= 30 else None


def confirm_with_5m(symbol, direction, entry_trigger, market_open, daily_price_date):
    data = get_intraday_5m(symbol)
    unavailable = {
        "5m confirmation": "UNAVAILABLE", "5m price": np.nan,
        "5m RSI": np.nan, "5m EMA trend": "Unavailable",
        "5m volume ratio": np.nan, "5m candle time": "Unavailable",
        "5m freshness": "No intraday data", "5m confirmed": False
    }
    if data is None or data.empty:
        return unavailable

    close = data["Close"].astype(float)
    volume = data["Volume"].astype(float)
    e9, e20 = ema(close, 9), ema(close, 20)
    rsi5 = rsi(close, 14)
    macd_line = ema(close, 12) - ema(close, 26)
    macd_signal = ema(macd_line, 9)
    avg_volume = volume.rolling(20).mean()

    price = float(close.iloc[-1])
    rsi_value = float(rsi5.iloc[-1]) if pd.notna(rsi5.iloc[-1]) else np.nan
    ema9_value, ema20_value = float(e9.iloc[-1]), float(e20.iloc[-1])
    volume_avg = float(avg_volume.iloc[-1]) if pd.notna(avg_volume.iloc[-1]) else 0.0
    volume_ratio = float(volume.iloc[-1] / volume_avg) if volume_avg > 0 else 0.0
    macd_ok_bull = float(macd_line.iloc[-1]) > float(macd_signal.iloc[-1])
    macd_ok_bear = float(macd_line.iloc[-1]) < float(macd_signal.iloc[-1])

    stamp = pd.Timestamp(data.index[-1])
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    stamp_ist = stamp.tz_convert("Asia/Kolkata")
    age_minutes = max(0.0, (pd.Timestamp.now(tz="Asia/Kolkata") - stamp_ist).total_seconds() / 60)
    same_daily_session = stamp_ist.date().isoformat() == str(daily_price_date)
    fresh = (age_minutes <= 20) if market_open else same_daily_session
    candle_text = stamp_ist.strftime("%d-%b %I:%M %p IST")

    if direction == "BULLISH":
        price_ok = price > entry_trigger
        trend_ok = price > ema9_value > ema20_value
        momentum_ok = pd.notna(rsi_value) and rsi_value >= 52 and macd_ok_bull
    else:
        price_ok = price < entry_trigger
        trend_ok = price < ema9_value < ema20_value
        momentum_ok = pd.notna(rsi_value) and rsi_value <= 48 and macd_ok_bear

    volume_ok = volume_ratio >= 1.0
    confirmed = bool(price_ok and trend_ok and momentum_ok and volume_ok and fresh)
    status = "CONFIRMED" if confirmed else ("STALE DATA — WAIT" if not fresh else "NOT CONFIRMED")

    return {
        "5m confirmation": status,
        "5m price": price,
        "5m RSI": rsi_value,
        "5m EMA trend": "Aligned" if trend_ok else "Not aligned",
        "5m volume ratio": volume_ratio,
        "5m candle time": candle_text,
        "5m freshness": "FRESH" if fresh else "STALE",
        "5m confirmed": confirmed
    }

def is_nse_market_hours(now=None):
    """Time/day-based NSE session check; exchange holidays are not independently verified."""
    now = now or datetime.now(IST)
    return now.weekday() < 5 and (now.hour, now.minute) >= (9, 15) and (now.hour, now.minute) < (15, 30)


def recommendation_status(direction, price, entry, target, stop):
    """Compare the selected reference price with the recommendation levels."""
    if direction == "BULLISH":
        if price >= target:
            return "TARGET HIT"
        if price <= stop:
            return "STOP-LOSS HIT"
        if price >= entry:
            return "ENTRY TRIGGERED — IN PROGRESS"
        return "WAITING FOR ENTRY"
    if price <= target:
        return "TARGET HIT"
    if price >= stop:
        return "STOP-LOSS HIT"
    if price <= entry:
        return "ENTRY TRIGGERED — IN PROGRESS"
    return "WAITING FOR ENTRY"


def analyse(sym,df,nifty):
    c,o,h,l,v=[df[k].astype(float) for k in ["Close","Open","High","Low","Volume"]]
    e20,e50,e200=ema(c,20),ema(c,50),ema(c,200)
    rv,av=rsi(c),atr(df)
    ax,pdi,mdi=adx_di(df)

    # MACD (12, 26, 9)
    macd_line=ema(c,12)-ema(c,26)
    macd_signal=ema(macd_line,9)
    macd_hist=macd_line-macd_signal

    # Prior completed 20-session range; exclude today's candle to avoid look-ahead.
    vol_avg=v.rolling(20).mean()
    resistance=h.shift(1).rolling(20).max()
    support=l.shift(1).rolling(20).min()

    z=pd.concat(
        [c,e20,e50,e200,rv,av,ax,pdi,mdi,vol_avg,resistance,support,
         macd_line,macd_signal,macd_hist],
        axis=1
    ).dropna()
    if len(z)<2:
        return None

    dt=z.index[-1]
    row=z.iloc[-1]
    price=float(row.iloc[0])

    # Weekly trend uses the last fully completed weekly candle.
    wk=df.resample("W-FRI").agg(
        {"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}
    ).dropna()
    wc=wk["Close"]
    wb=wr=False
    if len(wc)>=55:
        w20,w50=ema(wc,20),ema(wc,50)
        wb=bool(wc.iloc[-2]>w20.iloc[-2]>w50.iloc[-2])
        wr=bool(wc.iloc[-2]<w20.iloc[-2]<w50.iloc[-2])

    rel=0.0
    if nifty is not None and len(nifty)>=21 and len(c)>=21:
        rel=float((c.iloc[-1]/c.iloc[-21]-1)-(nifty.iloc[-1]/nifty.iloc[-21]-1))

    e20v,e50v,e200v=map(float,[row.iloc[1],row.iloc[2],row.iloc[3]])
    rsiv,atrv,adxv,pdi_v,mdi_v=map(float,[row.iloc[4],row.iloc[5],row.iloc[6],row.iloc[7],row.iloc[8]])
    volratio=float(v.loc[dt]/row.iloc[9]) if row.iloc[9] else 0.0
    resistance_v,support_v=map(float,[row.iloc[10],row.iloc[11]])
    macd_v,macd_sig,macd_h=map(float,[row.iloc[12],row.iloc[13],row.iloc[14]])

    macd_bull=macd_v>macd_sig and macd_h>0
    macd_bear=macd_v<macd_sig and macd_h<0

    # Score is a ranking heuristic, not a probability of profit.
    bull=0
    bear=0
    bull += 20 if price>e20v>e50v and e50v>e200v else 12 if price>e20v>e50v else 0
    bear += 20 if price<e20v<e50v and e50v<e200v else 12 if price<e20v<e50v else 0
    bull += 15 if wb else 0
    bear += 15 if wr else 0
    bull += 15 if adxv>=20 and pdi_v>mdi_v else 8 if pdi_v>mdi_v else 0
    bear += 15 if adxv>=20 and mdi_v>pdi_v else 8 if mdi_v>pdi_v else 0
    bull += 10 if 52<=rsiv<=70 else 5 if 50<rsiv<52 else 0
    bear += 10 if 30<=rsiv<=48 else 5 if 48<rsiv<50 else 0
    bull += 10 if macd_bull else 0
    bear += 10 if macd_bear else 0
    bull += 10 if rel>0.02 else 5 if rel>0 else 0
    bear += 10 if rel<-0.02 else 5 if rel<0 else 0
    bull += 5 if price>resistance_v else 0
    bear += 5 if price<support_v else 0
    bull += 5 if volratio>=1.2 and price>float(o.loc[dt]) else 0
    bear += 5 if volratio>=1.2 and price<float(o.loc[dt]) else 0

    direction="BULLISH" if bull>=bear else "BEARISH"
    score=int(max(bull,bear))
    weekly_ok=wb if direction=="BULLISH" else wr
    di_ok=pdi_v>mdi_v if direction=="BULLISH" else mdi_v>pdi_v
    macd_ok=macd_bull if direction=="BULLISH" else macd_bear
    extension=abs(price-e20v)/e20v*100 if e20v else 999

    # Entry trigger is the prior 20-session breakout/breakdown level.
    # A candidate is not an actionable entry until price confirms beyond this level.
    if direction=="BULLISH":
        entry_trigger=resistance_v*1.001
        trigger_met=price>=entry_trigger
        target=entry_trigger*1.10
        stop=max(0.01,entry_trigger-1.5*atrv)
        breakout_label="Break above"
    else:
        entry_trigger=support_v*0.999
        trigger_met=price<=entry_trigger
        target=entry_trigger*0.90
        stop=entry_trigger+1.5*atrv
        breakout_label="Break below"

    qualified=(
        score>=70 and weekly_ok and di_ok and macd_ok
        and adxv>=18 and extension<=8
    )

    reasons=[]
    if weekly_ok: reasons.append("weekly trend aligned")
    if di_ok and adxv>=18: reasons.append("ADX and directional movement confirm")
    if macd_ok: reasons.append("MACD momentum confirms")
    if (direction=="BULLISH" and rel>0) or (direction=="BEARISH" and rel<0):
        reasons.append("relative strength confirms")
    if volratio>=1.2: reasons.append("volume above 20-day average")
    if (direction=="BULLISH" and price>resistance_v) or (direction=="BEARISH" and price<support_v):
        reasons.append("20-day breakout/breakdown confirmed")

    return {
        "Stock":sym,
        "Direction":direction,
        "Score":score,
        "Latest close":price,
        "Entry trigger":entry_trigger,
        "Trigger status":"TRIGGER MET" if trigger_met else "WAIT FOR TRIGGER",
        "Underlying target (10%)":target,
        "Stop-loss":stop,
        "20D resistance":resistance_v,
        "20D support":support_v,
        "RSI":rsiv,
        "ADX":adxv,
        "MACD":"Bullish" if macd_bull else "Bearish" if macd_bear else "Neutral",
        "Relative strength (%)":rel*100,
        "Volume ratio":volratio,
        "Reason":", ".join(reasons) if reasons else "Trend/momentum conditions",
        "Price data date":str(dt.date()),
        "Qualified":qualified
    }

if "last_scan_ist" not in st.session_state:
    st.session_state.last_scan_ist = None

with st.spinner("Connecting to NSE official F&O contract file..."):
    symbols, universe_source = load_universe()

c1,c2=st.columns([1,2])
with c1: refresh=st.button("🔄 REFRESH SCAN",type="primary",use_container_width=True)
with c2:
    # Use a string timestamp so it survives Streamlit reruns consistently.
    last_text = st.session_state.get("last_scan_ist")
    legacy_last = st.session_state.get("last_scan")
    if not last_text and legacy_last:
        try:
            last_text = legacy_last.strftime("%d-%b-%Y %I:%M:%S %p IST")
        except Exception:
            last_text = str(legacy_last)
    if last_text:
        st.success("LAST SCAN COMPLETED: " + last_text)
    else:
        st.info("LAST SCAN COMPLETED: Not scanned yet — tap REFRESH SCAN")
session_mode = "MARKET OPEN — intraday reference" if is_nse_market_hours() else "MARKET CLOSED — closing-price reference"
st.caption(f"Price mode: {session_mode}")
st.caption(f"Loaded {len(symbols)} NSE F&O stock underlyings • Source: {universe_source}")
st.caption("No CSV upload or manual symbol entry is required.")

if "results" not in st.session_state: st.session_state.results=None
if "scan_stats" not in st.session_state: st.session_state.scan_stats=None

if not symbols:
    st.error("NSE F&O universe could not be loaded. No stocks will be scanned. Please try again later; the app will not substitute a manual stock list.")

if refresh:
    load_universe.clear()
    symbols, universe_source = load_universe()
    st.caption(f"Universe refreshed from: {universe_source}")
    if not symbols:
        st.error("NSE did not provide a valid F&O contract file. Scan cancelled; no fallback symbols are used.")
        st.stop()
    get_prices.clear(); get_nifty.clear(); get_intraday_5m.clear()
    market_open = is_nse_market_hours()
    with st.spinner(f"Scanning {len(symbols)} stocks from NSE's F&O universe. Please wait..."):
        prices=get_prices(symbols); nifty=get_nifty(); daily_candidates=[]
        for sym,frame in prices.items():
            try:
                item=analyse(sym,frame,nifty)
                if item and item["Qualified"]:
                    daily_candidates.append(item)
            except Exception:
                continue

        confirmed_rows=[]
        intraday_checked=0
        intraday_unavailable=0
        for candidate in sorted(daily_candidates, key=lambda x: x["Score"], reverse=True):
            intraday = confirm_with_5m(
                candidate["Stock"], candidate["Direction"], candidate["Entry trigger"],
                market_open, candidate["Price data date"]
            )
            intraday_checked += 1
            if intraday["5m confirmation"] == "UNAVAILABLE":
                intraday_unavailable += 1
            candidate.update(intraday)
            if market_open and pd.notna(intraday["5m price"]):
                candidate["Reference price"] = float(intraday["5m price"])
                candidate["Price basis"] = "Latest completed 5m price"
            else:
                candidate["Reference price"] = float(candidate["Latest close"])
                candidate["Price basis"] = "Latest daily closing price"
            ref_price = candidate["Reference price"]
            if candidate["Direction"] == "BULLISH":
                candidate["Trigger status"] = "TRIGGER MET" if ref_price >= candidate["Entry trigger"] else "WAIT FOR TRIGGER"
            else:
                candidate["Trigger status"] = "TRIGGER MET" if ref_price <= candidate["Entry trigger"] else "WAIT FOR TRIGGER"
            candidate["Recommendation status"] = recommendation_status(
                candidate["Direction"], ref_price, candidate["Entry trigger"],
                candidate["Underlying target (10%)"], candidate["Stop-loss"]
            )
            candidate["Status checked at"] = datetime.now(IST).strftime("%d-%b-%Y %I:%M %p IST")
            if intraday["5m confirmed"]:
                confirmed_rows.append(candidate)

        out=pd.DataFrame(confirmed_rows)
        if not out.empty:
            out=out.sort_values("Score",ascending=False).head(3).reset_index(drop=True)
        st.session_state.results=out
        st.session_state.scan_stats={
            "usable":len(prices), "universe":len(symbols),
            "daily_candidates":len(daily_candidates),
            "intraday_checked":intraday_checked,
            "intraday_unavailable":intraday_unavailable
        }
        completed_at = datetime.now(IST)
        st.session_state.last_scan = completed_at
        st.session_state.last_scan_ist = completed_at.strftime("%d-%b-%Y %I:%M:%S %p IST")
        # Re-render the page so the timestamp at the top reflects this completed scan.
        st.rerun()

if st.session_state.results is None:
    st.info("Tap REFRESH SCAN. The app will scan the loaded stock universe automatically.")
else:
    st.subheader("TOP QUALIFYING OPPORTUNITIES")
    result=st.session_state.results
    if result.empty:
        st.warning("No stocks passed the daily filters and session-appropriate 5-minute confirmation. No trade is better than a weak trade.")
    else:
        for i,row in result.iterrows():
            icon="🟢" if row["Direction"]=="BULLISH" else "🔴"
            with st.container(border=True):
                st.markdown(f"### #{i+1} {row['Stock']} {icon} {row['Direction']}")
                a,b,c,d=st.columns(4)
                a.metric("Technical score",f"{row['Score']}/100")
                reference_label = "Live-session reference" if row["Price basis"] == "Latest completed 5m price" else "Closing-price reference"
                b.metric(reference_label,f"₹{row['Reference price']:,.2f}")
                c.metric("Entry trigger",f"₹{row['Entry trigger']:,.2f}")
                d.metric("10% underlying target",f"₹{row['Underlying target (10%)']:,.2f}")
                e,f=st.columns(2)
                e.metric("Stop-loss",f"₹{row['Stop-loss']:,.2f}")
                f.metric("Entry status",row["Trigger status"])

                # Full-width status block prevents truncation on narrow mobile screens.
                recommendation_status = str(row["Recommendation status"])
                st.markdown("**STATUS VS RECOMMENDATION**")
                if recommendation_status == "TARGET HIT":
                    st.success("🎯 " + recommendation_status)
                elif recommendation_status == "STOP-LOSS HIT":
                    st.error("🛑 " + recommendation_status)
                elif recommendation_status == "ENTRY TRIGGERED — IN PROGRESS":
                    st.info("🔵 " + recommendation_status)
                else:
                    st.warning("⚪ " + recommendation_status)
                st.caption(f"Status checked at {row['Status checked at']} • Reference: {row['Price basis']}")
                st.caption(f"20D support ₹{row['20D support']:,.2f} • 20D resistance ₹{row['20D resistance']:,.2f}")
                st.markdown("**5-minute Yahoo Finance confirmation**")
                x1,x2,x3,x4=st.columns(4)
                x1.metric("5m price", "N/A" if pd.isna(row["5m price"]) else f"₹{row['5m price']:,.2f}")
                x2.metric("5m RSI", "N/A" if pd.isna(row["5m RSI"]) else f"{row['5m RSI']:.1f}")
                x3.metric("5m EMA trend", str(row["5m EMA trend"]))
                x4.metric("5m volume ratio", "N/A" if pd.isna(row["5m volume ratio"]) else f"{row['5m volume ratio']:.2f}x")
                st.caption(f"5m status: {row['5m confirmation']} • Last completed 5m candle: {row['5m candle time']} • Data: {row['5m freshness']}")
                st.write("**Why selected:** "+str(row["Reason"]))
                st.caption(f"RSI {row['RSI']:.1f} • ADX {row['ADX']:.1f} • MACD {row['MACD']} • Relative strength {row['Relative strength (%)']:+.2f}% • Volume ratio {row['Volume ratio']:.2f}x • Price data date {row['Price data date']}")
                st.info("During market hours, the reference is the latest completed Yahoo Finance 5-minute candle (not a guaranteed real-time broker quote); after market hours, it is the latest daily close. Confirm the quote and monthly option liquidity with your broker before trading.")
    stats=st.session_state.scan_stats or {}
    st.caption(f"Usable daily histories: {stats.get('usable',0)} / {stats.get('universe',0)} • Daily candidates: {stats.get('daily_candidates',0)} • 5m checked: {stats.get('intraday_checked',0)} • 5m unavailable: {stats.get('intraday_unavailable',0)}")
    if not result.empty:
        st.download_button("Download Top 3 CSV",result.to_csv(index=False).encode("utf-8"),"132_top3.csv","text/csv")

st.caption("During market hours, confirmation uses the latest completed 5-minute Yahoo Finance candle; after market hours, it uses the latest completed 5-minute candle from the same session as the latest daily close. Yahoo intraday data may be delayed, incomplete or unavailable; stale candles are rejected. Options-chain and strike selection remain separate. Recommendation status compares the selected reference price with entry, 10% target and stop-loss; it updates when you refresh the scan. Scores are rankings, not probabilities of profit.")
