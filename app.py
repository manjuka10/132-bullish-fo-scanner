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
st.caption("Top 3 NSE F&O stock setups • Monthly options workflow • Bullish and bearish")
st.warning("Research scanner only. Targets refer to the underlying share price. Actual monthly CE/PE strikes and premiums require broker-grade option-chain data.")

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

def analyse(sym,df,nifty):
    c,o,h,l,v=[df[k].astype(float) for k in ["Close","Open","High","Low","Volume"]]
    e20,e50,e200=ema(c,20),ema(c,50),ema(c,200)
    rv,av=rsi(c),atr(df); ax,pdi,mdi=adx_di(df)
    va=v.rolling(20).mean(); h20=h.shift(1).rolling(20).max(); l20=l.shift(1).rolling(20).min()
    z=pd.concat([c,e20,e50,e200,rv,av,ax,pdi,mdi,va,h20,l20],axis=1).dropna()
    if len(z)<2: return None
    dt=z.index[-1]; row=z.iloc[-1]; price=float(row.iloc[0])
    wk=df.resample("W-FRI").agg({"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}).dropna()
    wc=wk["Close"]; wb=wr=False
    if len(wc)>=55:
        w20,w50=ema(wc,20),ema(wc,50)
        wb=bool(wc.iloc[-2]>w20.iloc[-2]>w50.iloc[-2])
        wr=bool(wc.iloc[-2]<w20.iloc[-2]<w50.iloc[-2])
    rel=0.0
    if nifty is not None and len(nifty)>=21 and len(c)>=21:
        rel=float((c.iloc[-1]/c.iloc[-21]-1)-(nifty.iloc[-1]/nifty.iloc[-21]-1))
    e20v,e50v,e200v=map(float,[row.iloc[1],row.iloc[2],row.iloc[3]])
    rsiv,atrv,adxv,p,m=map(float,[row.iloc[4],row.iloc[5],row.iloc[6],row.iloc[7],row.iloc[8]])
    vr=float(v.loc[dt]/row.iloc[9]) if row.iloc[9] else 0
    ph,pl=float(row.iloc[10]),float(row.iloc[11])
    bull=(15 if price>e20v>e50v else 7 if price>e20v else 0)+(10 if e50v>e200v else 0)
    bear=(15 if price<e20v<e50v else 7 if price<e20v else 0)+(10 if e50v<e200v else 0)
    bull+=15 if adxv>=20 and p>m else 0; bear+=15 if adxv>=20 and m>p else 0
    bull+=10 if 52<=rsiv<=72 else 5 if 50<rsiv<52 else 0
    bear+=10 if 28<=rsiv<=48 else 5 if 48<=rsiv<50 else 0
    bull+=15 if rel>0.02 else 7 if rel>0 else 0
    bear+=15 if rel<-0.02 else 7 if rel<0 else 0
    bull+=10 if price>ph else 5 if price>float(o.loc[dt]) and price>e20v else 0
    bear+=10 if price<pl else 5 if price<float(o.loc[dt]) and price<e20v else 0
    bull+=10 if vr>=1.5 and price>float(o.loc[dt]) else 5 if vr>=1.1 and price>float(o.loc[dt]) else 0
    bear+=10 if vr>=1.5 and price<float(o.loc[dt]) else 5 if vr>=1.1 and price<float(o.loc[dt]) else 0
    bull+=15 if wb else 0; bear+=15 if wr else 0
    direction="BULLISH" if bull>=bear else "BEARISH"; score=int(max(bull,bear))
    weekly_ok=wb if direction=="BULLISH" else wr
    di_ok=p>m if direction=="BULLISH" else m>p
    extension=abs(price-e20v)/e20v*100
    qualified=score>=75 and weekly_ok and di_ok and adxv>=18 and extension<=8
    target=price*1.05 if direction=="BULLISH" else price*0.95
    stop=max(.01,price-1.5*atrv) if direction=="BULLISH" else price+1.5*atrv
    why=[]
    if weekly_ok: why.append("weekly trend aligned")
    if di_ok and adxv>=18: why.append("ADX/directional movement confirms")
    if (direction=="BULLISH" and rel>0) or (direction=="BEARISH" and rel<0): why.append("relative strength confirms")
    if vr>=1.1: why.append("volume above 20-day average")
    return {"Stock":sym,"Direction":direction,"Score":score,"Entry reference":price,
            "Underlying target":target,"Stop-loss":stop,"RSI":rsiv,"ADX":adxv,
            "Relative strength (%)":rel*100,"Reason":", ".join(why),
            "Price data date":str(dt.date()),"Qualified":qualified}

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
    get_prices.clear(); get_nifty.clear()
    with st.spinner(f"Scanning {len(symbols)} stocks from NSE's F&O universe. Please wait..."):
        prices=get_prices(symbols); nifty=get_nifty(); found=[]
        for sym,frame in prices.items():
            try:
                item=analyse(sym,frame,nifty)
                if item and item["Qualified"]: found.append(item)
            except Exception:
                pass
        out=pd.DataFrame(found)
        if not out.empty: out=out.sort_values("Score",ascending=False).head(3).reset_index(drop=True)
        st.session_state.results=out
        st.session_state.scan_stats={"usable":len(prices),"universe":len(symbols)}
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
        st.warning("No stocks passed the strict filters. No trade is better than a weak trade.")
    else:
        for i,row in result.iterrows():
            icon="🟢" if row["Direction"]=="BULLISH" else "🔴"
            with st.container(border=True):
                st.markdown(f"### #{i+1} {row['Stock']} {icon} {row['Direction']}")
                a,b,c,d=st.columns(4)
                a.metric("Score",f"{row['Score']}/100")
                b.metric("Entry reference",f"₹{row['Entry reference']:,.2f}")
                c.metric("Underlying target",f"₹{row['Underlying target']:,.2f}")
                d.metric("Stop-loss",f"₹{row['Stop-loss']:,.2f}")
                st.write("**Why selected:** "+str(row["Reason"]))
                st.caption(f"RSI {row['RSI']:.1f} • ADX {row['ADX']:.1f} • Relative strength {row['Relative strength (%)']:+.2f}% • Price data date {row['Price data date']}")
                st.info("Entry is the latest daily close reference, not a live order price. Confirm current price and entry trigger with your broker.")
    stats=st.session_state.scan_stats or {}
    st.caption(f"Usable price histories: {stats.get('usable',0)} / {stats.get('universe',0)}")
    if not result.empty:
        st.download_button("Download Top 3 CSV",result.to_csv(index=False).encode("utf-8"),"132_top3.csv","text/csv")

st.caption("This version ranks underlying stock setups. Live monthly CE/PE strike and premium selection still needs a broker options-chain API. Scores are rankings, not probabilities of profit.")
