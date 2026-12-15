import streamlit as st
from streamlit_autorefresh import st_autorefresh
import pandas as pd
import numpy as np
import yfinance as yf
import requests, re, io, zipfile, html, sqlite3, uuid
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(page_title="1-3-2 Trade Finder", page_icon="📈", layout="wide")
IST = ZoneInfo("Asia/Kolkata")

st.title("📈 1-3-2 Trade Finder")
st.caption("NSE F&O • Top 3 bullish and bearish setups • 10% target")

TRADE_DB = "active_trades.db"


def get_trade_connection():
    conn = sqlite3.connect(TRADE_DB, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS active_trades (
            trade_id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            direction TEXT NOT NULL,
            entry_price REAL NOT NULL,
            target_price REAL NOT NULL,
            stop_price REAL NOT NULL,
            quantity INTEGER NOT NULL,
            entry_date TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ACTIVE',
            last_price REAL,
            last_checked TEXT,
            exit_price REAL,
            exit_date TEXT
        )
    """)
    conn.commit()
    return conn


def add_active_trade(symbol, direction, entry, target, stop, quantity):
    conn = get_trade_connection()
    trade_id = uuid.uuid4().hex[:12]
    conn.execute(
        """INSERT INTO active_trades
        (trade_id,symbol,direction,entry_price,target_price,stop_price,quantity,entry_date,status)
        VALUES (?,?,?,?,?,?,?,?, 'ACTIVE')""",
        (trade_id, symbol, direction, float(entry), float(target), float(stop),
         int(quantity), datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()


def get_active_trades():
    conn = get_trade_connection()
    rows = conn.execute(
        "SELECT * FROM active_trades WHERE status IN ('ACTIVE','TARGET HIT','STOP-LOSS HIT') ORDER BY entry_date"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def update_active_trade_price(trade_id, price):
    conn = get_trade_connection()
    row = conn.execute("SELECT * FROM active_trades WHERE trade_id=?", (trade_id,)).fetchone()
    if row:
        status = "ACTIVE"
        if row["direction"] == "BULLISH":
            if price >= row["target_price"]:
                status = "TARGET HIT"
            elif price <= row["stop_price"]:
                status = "STOP-LOSS HIT"
        else:
            if price <= row["target_price"]:
                status = "TARGET HIT"
            elif price >= row["stop_price"]:
                status = "STOP-LOSS HIT"
        conn.execute(
            "UPDATE active_trades SET last_price=?, last_checked=?, status=? WHERE trade_id=?",
            (float(price), datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"), status, trade_id)
        )
        conn.commit()
    conn.close()


def close_active_trade(trade_id, exit_price):
    conn = get_trade_connection()
    conn.execute(
        """UPDATE active_trades SET status='EXITED', exit_price=?, exit_date=?
        WHERE trade_id=? AND status='ACTIVE'""",
        (float(exit_price), datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"), trade_id)
    )
    conn.commit()
    conn.close()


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

@st.cache_data(ttl=86400, show_spinner=False)
def get_nse_fo_holidays():
    """Fetch NSE's official F&O trading holiday calendar. Returns None if unavailable."""
    url = "https://www.nseindia.com/api/holiday-master?type=trading"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.nseindia.com/"
    }
    try:
        session = requests.Session()
        session.headers.update(headers)
        # NSE may require an initial homepage request to establish session cookies.
        session.get("https://www.nseindia.com/", timeout=10)
        response = session.get(url, timeout=15)
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("FO", []) if isinstance(payload, dict) else []
        holidays = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            raw_date = next(
                (row[k] for k in ("tradingDate", "trading_date", "date", "holidayDate") if row.get(k)),
                None
            )
            if raw_date:
                parsed = pd.to_datetime(raw_date, dayfirst=True, errors="coerce")
                if pd.notna(parsed):
                    holidays.add(parsed.date().isoformat())
        return holidays if holidays else None
    except Exception:
        return None


def get_market_session(now=None):
    """Return MARKET OPEN/CLOSED/HOLIDAY or UNKNOWN when NSE holiday data is unavailable."""
    now = now or datetime.now(IST)
    holidays = get_nse_fo_holidays()
    if holidays is None:
        return "SESSION DATA UNAVAILABLE"
    if now.date().isoformat() in holidays:
        return "MARKET HOLIDAY"
    if now.weekday() >= 5:
        return "MARKET CLOSED"
    if (now.hour, now.minute) < (9, 15) or (now.hour, now.minute) >= (15, 30):
        return "MARKET CLOSED"
    return "MARKET OPEN"


def is_nse_market_hours(now=None):
    return get_market_session(now) == "MARKET OPEN"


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

market_session = get_market_session()
auto_tick = 0
if market_session == "MARKET OPEN":
    auto_tick = st_autorefresh(interval=300000, key="trade_finder_auto_refresh", limit=None)

with st.spinner("Loading NSE F&O universe..."):
    symbols, universe_source = load_universe()

c1,c2=st.columns([1,2])
with c1:
    manual_refresh = st.button("🔄 REFRESH SCAN",type="primary",use_container_width=True)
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
session_mode = get_market_session()
price_mode = "Live 5m price" if session_mode == "MARKET OPEN" else "Closing price"
st.caption(f"{session_mode} • {price_mode} • {len(symbols)} F&O stocks")
if session_mode == "MARKET OPEN":
    st.caption("Published recommendations are monitored every 5 minutes. Tap REFRESH SCAN to search the full F&O universe again.")
if session_mode == "SESSION DATA UNAVAILABLE":
    st.caption("NSE holiday calendar unavailable: automatic scanning paused until session data is available.")


if "results" not in st.session_state: st.session_state.results=None
if "scan_stats" not in st.session_state: st.session_state.scan_stats=None
if "last_auto_tick" not in st.session_state: st.session_state.last_auto_tick = 0

new_auto_tick = market_session == "MARKET OPEN" and auto_tick > st.session_state.last_auto_tick
auto_refresh = new_auto_tick and st.session_state.results is not None
if new_auto_tick:
    st.session_state.last_auto_tick = auto_tick

if not symbols:
    st.error("NSE F&O universe could not be loaded. No stocks will be scanned. Please try again later; the app will not substitute a manual stock list.")

if auto_refresh:
    monitored = st.session_state.results.copy()
    if monitored is not None and not monitored.empty:
        for idx, candidate in monitored.iterrows():
            intraday = confirm_with_5m(
                candidate["Stock"], candidate["Direction"], candidate["Entry trigger"],
                True, candidate["Price data date"]
            )
            candidate.update(intraday)
            if pd.notna(intraday["5m price"]):
                ref_price = float(intraday["5m price"])
                monitored.at[idx, "Reference price"] = ref_price
                monitored.at[idx, "Price basis"] = "Latest completed 5m price"
                if candidate["Direction"] == "BULLISH":
                    monitored.at[idx, "Trigger status"] = "TRIGGER MET" if ref_price >= candidate["Entry trigger"] else "WAIT FOR TRIGGER"
                else:
                    monitored.at[idx, "Trigger status"] = "TRIGGER MET" if ref_price <= candidate["Entry trigger"] else "WAIT FOR TRIGGER"
                monitored.at[idx, "Recommendation status"] = recommendation_status(
                    candidate["Direction"], ref_price, candidate["Entry trigger"],
                    candidate["Underlying target (10%)"], candidate["Stop-loss"]
                )
            monitored.at[idx, "5m confirmation"] = intraday["5m confirmation"]
            monitored.at[idx, "5m price"] = intraday["5m price"]
            monitored.at[idx, "5m RSI"] = intraday["5m RSI"]
            monitored.at[idx, "5m EMA trend"] = intraday["5m EMA trend"]
            monitored.at[idx, "5m volume ratio"] = intraday["5m volume ratio"]
            monitored.at[idx, "5m candle time"] = intraday["5m candle time"]
            monitored.at[idx, "5m freshness"] = intraday["5m freshness"]
            monitored.at[idx, "Status checked at"] = datetime.now(IST).strftime("%d-%b-%Y %I:%M %p IST")
        st.session_state.results = monitored
        checked_at = datetime.now(IST)
        st.session_state.last_scan_ist = checked_at.strftime("%d-%b-%Y %I:%M:%S %p IST")
        st.rerun()

if manual_refresh:
    load_universe.clear()
    symbols, universe_source = load_universe()
    if not symbols:
        st.error("NSE F&O universe unavailable. Scan cancelled.")
        st.stop()
    get_prices.clear()
    get_nifty.clear()
    get_intraday_5m.clear()
    market_open = get_market_session() == "MARKET OPEN"
    scan_label = "Scanning"
    with st.spinner(f"{scan_label} {len(symbols)} NSE F&O stocks..."):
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

st.subheader("MY ACTIVE TRADES")
active_trades = get_active_trades()
if not active_trades:
    st.caption("No active trades yet. Add a trade from any stock recommendation below.")
else:
    for trade in active_trades:
        live_data = confirm_with_5m(
            trade["symbol"], trade["direction"], trade["entry_price"],
            get_market_session() == "MARKET OPEN", datetime.now(IST).date().isoformat()
        )
        if get_market_session() == "MARKET OPEN" and pd.notna(live_data.get("5m price")):
            monitor_price = float(live_data["5m price"])
        else:
            daily = get_prices([trade["symbol"]]).get(trade["symbol"])
            monitor_price = float(daily["Close"].dropna().iloc[-1]) if daily is not None and not daily.empty else None
        if monitor_price is not None:
            update_active_trade_price(trade["trade_id"], monitor_price)
        stt = "ACTIVE"
        conn = get_trade_connection()
        rec = conn.execute("SELECT * FROM active_trades WHERE trade_id=?", (trade["trade_id"],)).fetchone()
        conn.close()
        if rec:
            stt = rec["status"]
            pnl = ((monitor_price - trade["entry_price"]) * trade["quantity"]
                   if trade["direction"] == "BULLISH" else
                   (trade["entry_price"] - monitor_price) * trade["quantity"]) if monitor_price is not None else None
            with st.container(border=True):
                top1,top2,top3=st.columns([2,1,1])
                top1.markdown(f"**{trade['symbol']} · {trade['direction']}**")
                top2.metric("LTP", "—" if monitor_price is None else f"₹{monitor_price:,.2f}")
                top3.metric("P&L (approx.)", "—" if pnl is None else f"₹{pnl:,.2f}")
                st.caption(f"Entry ₹{trade['entry_price']:,.2f} · Target ₹{trade['target_price']:,.2f} · SL ₹{trade['stop_price']:,.2f} · Qty {trade['quantity']} · {stt}")
                if stt == "TARGET HIT":
                    st.success("TARGET HIT")
                elif stt == "STOP-LOSS HIT":
                    st.error("STOP-LOSS HIT")
                if stt == "ACTIVE":
                    with st.form(f"exit_{trade['trade_id']}"):
                        exit_price = st.number_input("Exit price", min_value=0.01, value=float(monitor_price or trade["entry_price"]), step=0.05, key=f"exitprice_{trade['trade_id']}")
                        if st.form_submit_button("Mark as exited"):
                            close_active_trade(trade["trade_id"], exit_price)
                            st.rerun()

if st.session_state.results is None:
    st.info("Tap REFRESH SCAN to find qualifying stocks.")
else:
    st.subheader("TOP QUALIFYING OPPORTUNITIES")
    result=st.session_state.results
    if result.empty:
        st.warning("No qualifying stocks found in this scan.")
    else:
        st.markdown("""
        <style>
        .trade-card {border:1px solid #343943;border-radius:13px;padding:12px;margin:8px 0 14px 0;background:rgba(120,130,145,.055);}
        .trade-head {display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px;}
        .trade-name {font-size:18px;font-weight:750;letter-spacing:.2px;}
        .trade-dir {font-size:11px;font-weight:750;padding:5px 9px;border-radius:20px;white-space:nowrap;}
        .bull {background:rgba(22,163,74,.17);color:#4ade80;}
        .bear {background:rgba(239,68,68,.17);color:#f87171;}
        .trade-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;}
        .trade-cell {min-width:0;background:rgba(120,130,145,.09);border-radius:8px;padding:8px 9px;}
        .trade-label {font-size:10px;color:#9ca3af;line-height:1.2;margin-bottom:4px;}
        .trade-value {font-size:17px;font-weight:650;line-height:1.2;overflow-wrap:anywhere;}
        .trade-status {margin-top:9px;padding:8px 10px;border-radius:8px;font-size:12px;font-weight:700;}
        .status-target {background:rgba(22,163,74,.16);color:#4ade80;}
        .status-stop {background:rgba(239,68,68,.16);color:#f87171;}
        .status-progress {background:rgba(59,130,246,.16);color:#60a5fa;}
        .status-wait {background:rgba(148,163,184,.15);color:#cbd5e1;}
        .trade-subhead {font-size:11px;font-weight:700;margin:10px 0 6px 0;color:#cbd5e1;}
        .trade-mini {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;}
        .trade-mini .trade-cell {padding:7px 6px;}
        .trade-mini .trade-value {font-size:13px;}
        .trade-foot {font-size:10px;color:#9ca3af;margin-top:7px;line-height:1.35;}
        @media (max-width:380px) {
          .trade-card {padding:9px;}
          .trade-value {font-size:15px;}
          .trade-mini {grid-template-columns:repeat(2,minmax(0,1fr));}
        }
        </style>
        """, unsafe_allow_html=True)

        for i,row in result.iterrows():
            direction = str(row["Direction"])
            direction_class = "bull" if direction == "BULLISH" else "bear"
            direction_icon = "🟢" if direction == "BULLISH" else "🔴"
            status = str(row["Recommendation status"])
            if status == "TARGET HIT":
                status_class, status_text = "status-target", "🎯 TARGET HIT"
            elif status == "STOP-LOSS HIT":
                status_class, status_text = "status-stop", "🛑 STOP-LOSS HIT"
            elif status == "ENTRY TRIGGERED — IN PROGRESS":
                status_class, status_text = "status-progress", "● ENTRY TRIGGERED — IN PROGRESS"
            else:
                status_class, status_text = "status-wait", "○ WAITING FOR ENTRY"

            reference_label = "Live price" if row["Price basis"] == "Latest completed 5m price" else "Close"
            price_5m = "—" if pd.isna(row["5m price"]) else f"₹{row['5m price']:,.2f}"
            rsi_5m = "—" if pd.isna(row["5m RSI"]) else f"{row['5m RSI']:.1f}"
            vol_5m = "—" if pd.isna(row["5m volume ratio"]) else f"{row['5m volume ratio']:.2f}x"

            st.markdown(f"""
            <div class="trade-card">
              <div class="trade-head">
                <div class="trade-name">#{i+1} {html.escape(str(row['Stock']))} {direction_icon}</div>
                <div class="trade-dir {direction_class}">{direction}</div>
              </div>
              <div class="trade-grid">
                <div class="trade-cell"><div class="trade-label">TECH SCORE</div><div class="trade-value">{int(row['Score'])}/100</div></div>
                <div class="trade-cell"><div class="trade-label">{reference_label.upper()}</div><div class="trade-value">₹{row['Reference price']:,.2f}</div></div>
                <div class="trade-cell"><div class="trade-label">ENTRY</div><div class="trade-value">₹{row['Entry trigger']:,.2f}</div></div>
                <div class="trade-cell"><div class="trade-label">10% TARGET</div><div class="trade-value">₹{row['Underlying target (10%)']:,.2f}</div></div>
                <div class="trade-cell"><div class="trade-label">STOP-LOSS</div><div class="trade-value">₹{row['Stop-loss']:,.2f}</div></div>
                <div class="trade-cell"><div class="trade-label">ENTRY STATUS</div><div class="trade-value">{html.escape(str(row['Trigger status']))}</div></div>
              </div>
              <div class="trade-status {status_class}">{status_text}</div>
              <div class="trade-subhead">5-MIN CONFIRMATION · {html.escape(str(row['5m confirmation']))}</div>
              <div class="trade-mini">
                <div class="trade-cell"><div class="trade-label">5M PRICE</div><div class="trade-value">{price_5m}</div></div>
                <div class="trade-cell"><div class="trade-label">5M RSI</div><div class="trade-value">{rsi_5m}</div></div>
                <div class="trade-cell"><div class="trade-label">EMA TREND</div><div class="trade-value">{html.escape(str(row['5m EMA trend']))}</div></div>
                <div class="trade-cell"><div class="trade-label">VOLUME</div><div class="trade-value">{vol_5m}</div></div>
              </div>
              <div class="trade-foot">RSI {row['RSI']:.1f} · ADX {row['ADX']:.1f} · MACD {html.escape(str(row['MACD']))} · RS {row['Relative strength (%)']:+.1f}%</div>
              <div class="trade-foot">Checked {html.escape(str(row['Status checked at']))} · 5m candle {html.escape(str(row['5m candle time']))}</div>
            </div>
            """, unsafe_allow_html=True)

            add_key = f"add_trade_{row['Stock']}"
            if st.button(f"＋ ADD {row['Stock']} TO ACTIVE TRADES", key=add_key, use_container_width=True):
                st.session_state[f"show_trade_form_{row['Stock']}"] = True
            if st.session_state.get(f"show_trade_form_{row['Stock']}", False):
                with st.form(f"trade_form_{row['Stock']}"):
                    st.markdown(f"**Confirm actual {row['Stock']} execution details**")
                    actual_entry = st.number_input("Your executed entry price (₹)", min_value=0.01, value=float(row["Reference price"]), step=0.05)
                    actual_qty = st.number_input("Quantity", min_value=1, value=1, step=1)
                    actual_target = st.number_input("Target price (₹)", min_value=0.01, value=float(row["Underlying target (10%)"]), step=0.05)
                    actual_stop = st.number_input("Stop-loss price (₹)", min_value=0.01, value=float(row["Stop-loss"]), step=0.05)
                    save_col,cancel_col=st.columns(2)
                    save_trade = save_col.form_submit_button("SAVE TRADE", use_container_width=True)
                    cancel_trade = cancel_col.form_submit_button("CANCEL", use_container_width=True)
                    if save_trade:
                        add_active_trade(str(row["Stock"]), str(row["Direction"]), actual_entry, actual_target, actual_stop, int(actual_qty))
                        st.session_state[f"show_trade_form_{row['Stock']}"] = False
                        st.rerun()
                    if cancel_trade:
                        st.session_state[f"show_trade_form_{row['Stock']}"] = False
                        st.rerun()
    if not result.empty:
        st.download_button("Download Top 3 CSV",result.to_csv(index=False).encode("utf-8"),"132_top3.csv","text/csv")


