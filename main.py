import copy, itertools, json, math, os, re, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np, pandas as pd, requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="QuantLab")
app.add_middleware(GZipMiddleware, minimum_size=1000)   # big backtests send several MB of JSON - compress it
CAP = 50000                                              # max candles per backtest (Binance / Yahoo)
HERE = os.path.dirname(os.path.abspath(__file__))
BASES = ["https://data-api.binance.vision", "https://api.binance.com", "https://api1.binance.com", "https://api.binance.us"]
TF = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240, "1d": 1440}
GROUPS = ("arm_long", "entry_long", "exit_long", "arm_short", "entry_short", "exit_short")
CACHE = {}

# ---------------- data ----------------
_OK_BASE = [None]                      # the host that answered last time is tried first

def _get(path, params):
    err = None
    for b in ([_OK_BASE[0]] if _OK_BASE[0] else []) + [x for x in BASES if x != _OK_BASE[0]]:
        try:
            r = requests.get(b + path, params=params, timeout=20)
            if r.status_code == 200:
                _OK_BASE[0] = b
                return r.json()
            err = r.text[:200]
        except requests.RequestException as e:
            err = str(e)
    raise HTTPException(502, f"Data source error (shared server IP may be rate-limited, try again in a few minutes): {err}")

@app.get("/api/source")
def api_source():
    """Which Binance host does THIS server actually get data from? (shown in the UI; US servers are blocked by the global hosts)"""
    out, used = [], None
    for b in BASES:
        try:
            st = requests.get(b + "/api/v3/klines", params={"symbol": "BTCUSDT", "interval": "1h", "limit": 1}, timeout=8).status_code
        except requests.RequestException as e:
            st = str(e)[:40]
        out.append(dict(host=b, status=st))
        if st == 200 and used is None:
            used = b
    return dict(used=used, tried=out)

@app.get("/api/symbols")
def symbols():
    c = CACHE.get("sym")
    if not c or time.time() - c[0] > 3600:
        d = _get("/api/v3/exchangeInfo", {})
        s = sorted(x["symbol"] for x in d["symbols"] if x["status"] == "TRADING" and x["quoteAsset"] in ("USDT", "USDC", "FDUSD", "BTC"))
        CACHE["sym"] = c = (time.time(), s)
    return c[1]

def load(sym, tf, n):
    c = CACHE.get((sym, tf))
    if c and time.time() - c[0] < 300 and len(c[1]) >= n:
        return c[1].tail(n).reset_index(drop=True)
    rows, end = [], None
    need = n                               # rows to fetch, as the one-by-one walk below always did (the still-forming candle is dropped afterwards)
    done = False
    if need > 1500 and tf in TF:           # long history: fetch the 1000-candle pages side by side (about 5x faster than one by one)
        tfms = TF[tf] * 60000
        last = _get("/api/v3/klines", {"symbol": sym, "interval": tf, "limit": 1})
        if last:
            s0 = last[0][0] - 999 * tfms

            def page(k):
                s = s0 - k * 1000 * tfms
                return _get("/api/v3/klines", {"symbol": sym, "interval": tf, "startTime": s, "endTime": s + 1000 * tfms - 1, "limit": 1000})
            with ThreadPoolExecutor(max_workers=6) as ex:
                got = list(ex.map(page, range(-(-need // 1000))))
            byt = {r[0]: r for d in got for r in d}
            rows = [byt[k] for k in sorted(byt)][-need:]
            done = len(rows) >= need or any(len(d) == 0 for d in got)    # an empty page = the history has been used up
    if not done:                   # short history or gaps in it: the exact one-by-one walk back
        rows, end = [], None
        while len(rows) < n:
            p = {"symbol": sym, "interval": tf, "limit": min(1000, n + 1 - len(rows))}
            if end:
                p["endTime"] = end
            d = _get("/api/v3/klines", p)
            if not d:
                break
            rows = d + rows
            end = d[0][0] - 1
            if len(d) < p["limit"]:
                break
    if len(rows) < 100:
        raise HTTPException(400, "Not enough data for this symbol/interval")
    df = pd.DataFrame(rows).iloc[:-1, :6]  # drop still-forming candle
    df.columns = ["t", "open", "high", "low", "close", "volume"]
    df = df.astype(float)
    df["t"] = (df["t"] // 1000).astype(int)
    CACHE[(sym, tf)] = (time.time(), df)
    return df.tail(n).reset_index(drop=True)

def load_range(sym, tf, a, b, cap=CAP):
    """Candles between two dates (UTC, ms). Only the start -> end window, max 20,000 candles."""
    tfms = TF[tf] * 60000
    if a is None:
        a = b - cap * tfms
    key = (sym, tf, a, b)
    c = CACHE.get(key)
    if c and time.time() - c[0] < 300:
        return c[1]
    rows, cur = [], a
    while len(rows) < cap:
        p = {"symbol": sym, "interval": tf, "limit": 1000, "startTime": cur}
        if b:
            p["endTime"] = b
        d = _get("/api/v3/klines", p)
        if not d:
            break
        rows += d
        cur = d[-1][0] + 1
        if len(d) < 1000:
            break
    rows = [r for r in rows if r[0] + tfms <= time.time() * 1000]  # drop candles still forming
    if len(rows) < 100:
        raise HTTPException(400, "Not enough data in this date range (need at least 100 candles)")
    df = pd.DataFrame(rows).iloc[:, :6]
    df.columns = ["t", "open", "high", "low", "close", "volume"]
    df = df.astype(float)
    df["t"] = (df["t"] // 1000).astype(int)
    CACHE[key] = (time.time(), df)
    return df

# ---------------- futures / gold via Yahoo Finance (NQ, S&P 500, Gold) ----------------
YF = {"NQ": "NQ=F", "NQ1": "NQ=F", "NASDAQ": "NQ=F", "NASDAQ100": "NQ=F", "NDX": "NQ=F", "MNQ": "MNQ=F",
      "ES": "ES=F", "ES1": "ES=F", "SPX": "ES=F", "SPX500": "ES=F", "SP500": "ES=F", "SNP": "ES=F", "SNP500": "ES=F", "MES": "MES=F",
      "GOLD": "GC=F", "GC": "GC=F", "GC1": "GC=F", "XAU": "GC=F", "XAUUSD": "GC=F", "MGC": "MGC=F"}
YLIM = {"1m": ("1m", 6), "3m": ("1m", 6), "5m": ("5m", 59), "15m": ("15m", 59), "30m": ("30m", 59),
        "1h": ("60m", 729), "2h": ("60m", 729), "4h": ("60m", 729), "1d": ("1d", 36500)}
RESAMPLE = {"3m": "3min", "2h": "2h", "4h": "4h"}

def _yahoo_get(tick, interval, p1, p2):
    err = None
    for host in ("query1", "query2"):
        try:
            r = requests.get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{tick}", timeout=25,
                             params={"interval": interval, "period1": int(p1), "period2": int(p2)},
                             headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"})
            ch = r.json().get("chart", {})
            if ch.get("error"):
                err = ch["error"].get("description") or str(ch["error"])
                continue
            res = (ch.get("result") or [None])[0]
            if res and res.get("timestamp"):
                return res
            err = "no data returned"
        except Exception as e:
            err = str(e)
    raise HTTPException(502, f"Yahoo data error for {tick}: {str(err)[:140]}")

def load_yahoo(tick, tf, n, a=None, b=None):
    """NQ / ES / Gold futures candles. dk = CME trading day (a new day starts 18:00 New York time)."""
    key = (tick, tf, n if (a is None and b is None) else 0, a, b)
    c = CACHE.get(key)
    if c and time.time() - c[0] < 300:
        return c[1]
    yi, lim = YLIM[tf]
    now = time.time()
    p2 = min(b / 1000, now) if b else now
    p1 = max((a / 1000) if a else p2 - lim * 86400, now - lim * 86400)   # Yahoo keeps only limited intraday history
    if p1 >= p2:
        raise HTTPException(400, f"That date range is outside Yahoo's history for {tf} candles (1m ~6 days, 5-30m ~59 days, 1h ~2 years)")
    res = _yahoo_get(tick, yi, p1, p2)
    qd = res["indicators"]["quote"][0]
    df = pd.DataFrame({"t": res["timestamp"], "open": qd["open"], "high": qd["high"], "low": qd["low"], "close": qd["close"], "volume": qd.get("volume") or 0})
    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
    df = df.astype(float)
    if tf in RESAMPLE:
        g = df.set_index(pd.to_datetime(df["t"], unit="s", utc=True)).drop(columns="t").resample(RESAMPLE[tf], origin="start_day").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open"])
        df = g.reset_index(drop=True)
        df.insert(0, "t", ((g.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype(float))
    df["t"] = df["t"].astype(int)
    df = df[df["t"] + TF[tf] * 60 <= now].reset_index(drop=True)          # drop the candle still forming
    if len(df) < 100:
        raise HTTPException(400, f"Only {len(df)} candles available from Yahoo for {tf} (history: 1m ~6 days, 5-30m ~59 days, 1h ~2 years). Try a bigger timeframe or an earlier date.")
    loc = pd.to_datetime(df["t"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta(hours=6)
    df["dk"] = (loc.dt.normalize() - pd.Timestamp("1970-01-01")).dt.days.astype(int)
    if a is None and b is None:
        df = df.tail(n).reset_index(drop=True)
    CACHE[key] = (time.time(), df)
    return df

def _dk(df):
    """Trading-day index: UTC day for crypto, CME session day for futures."""
    return df["dk"] if "dk" in df else df["t"] // 86400

def _vk(df):
    """Key that restarts the VWAP: the trading day (default), the trading week (Monday start) or the calendar month (strategy option vwap_anchor)."""
    dk, a = _dk(df), df.attrs.get("vwap_anchor")
    if a == "week":
        return (dk + 3) // 7
    if a == "month":
        d = pd.to_datetime(dk.to_numpy(dtype="int64") * 86400, unit="s")
        return pd.Series(d.year * 12 + d.month, index=df.index)
    return dk

# ---------------- CSV import (any market, any history) ----------------
CSVS = {}
CSV_CAP = 60000
CSV_TZ = ("UTC", "Asia/Kolkata", "America/New_York", "Europe/London", "Europe/Zurich", "Europe/Athens")  # Athens = typical MT4/MT5 broker time (GMT+2 / +3)
BASES_MIN = [1, 3, 5, 15, 30, 60, 120, 240, 1440]

def _ptime(s, tz):
    s = s.astype(str).str.strip()
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9:                                     # unix seconds / milliseconds
        return pd.to_datetime(num, unit="ms" if num.median() > 1e11 else "s", utc=True, errors="coerce")
    f = s.iloc[0]
    if re.match(r"^\d{4}\.\d{2}\.\d{2}", f):                         # MT4: 2024.01.02
        s = s.str.replace(r"^(\d{4})\.(\d{2})\.(\d{2})", r"\1-\2-\3", regex=True)
    t = pd.to_datetime(s, dayfirst=bool(re.match(r"^\d{2}[./]\d{2}[./]\d{4}", f)), errors="coerce")
    if t.dt.tz is None:
        return t.dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    return t.dt.tz_convert("UTC")

def parse_csv(text, tz="UTC"):
    import io
    try:
        raw = pd.read_csv(io.StringIO(text), sep=None, engine="python", header=None, dtype=str, skip_blank_lines=True)
    except Exception as e:
        raise HTTPException(400, f"Could not read this file as CSV ({str(e)[:80]})")
    if raw.shape[1] < 5 or len(raw) < 10:
        raise HTTPException(400, "CSV needs at least: time, open, high, low, close")
    head = [str(x).strip().lower() for x in raw.iloc[0]]
    vol = None
    if re.search(r"open|high|low|close", " ".join(head)):            # file has a header row
        raw = raw.iloc[1:]
        col = lambda *ks: next((i for i, h in enumerate(head) if any(k in h for k in ks) and "interest" not in h), None)
        io_, ih, il, ic, iv = col("open"), col("high"), col("low"), col("close"), col("vol")
        tcols = [i for i, h in enumerate(head) if re.search(r"time|date|gmt|stamp", h)]
        if None in (io_, ih, il, ic) or not tcols:
            raise HTTPException(400, f"Could not find time/open/high/low/close columns in header: {head[:8]}")
        ts = raw.iloc[:, tcols[0]] if len(tcols) == 1 else raw.iloc[:, tcols[0]].astype(str) + " " + raw.iloc[:, tcols[1]].astype(str)
        o, h, l, c = (raw.iloc[:, i] for i in (io_, ih, il, ic))
        vol = raw.iloc[:, iv] if iv is not None else None
    else:                                                            # no header: [dt,o,h,l,c,(v)] or MT4 [date,time,o,h,l,c,(v)]
        if raw.shape[1] >= 6 and re.match(r"^\d{1,2}:\d{2}", str(raw.iloc[0, 1]).strip()):
            ts = raw.iloc[:, 0].astype(str) + " " + raw.iloc[:, 1].astype(str)
            o, h, l, c = (raw.iloc[:, i] for i in (2, 3, 4, 5))
            vol = raw.iloc[:, 6] if raw.shape[1] > 6 else None
        else:
            ts = raw.iloc[:, 0]
            o, h, l, c = (raw.iloc[:, i] for i in (1, 2, 3, 4))
            vol = raw.iloc[:, 5] if raw.shape[1] > 5 else None
    t = _ptime(ts, tz)
    df = pd.DataFrame({"ts": t.values if hasattr(t, "values") else t, "open": pd.to_numeric(o, errors="coerce"), "high": pd.to_numeric(h, errors="coerce"),
                       "low": pd.to_numeric(l, errors="coerce"), "close": pd.to_numeric(c, errors="coerce"),
                       "volume": pd.to_numeric(vol, errors="coerce").fillna(0) if vol is not None else 1.0})
    df = df.dropna(subset=["ts", "open", "high", "low", "close"])
    df["t"] = ((pd.to_datetime(df["ts"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64")
    df = df.drop(columns="ts").sort_values("t").drop_duplicates("t").reset_index(drop=True)
    df = df[["t", "open", "high", "low", "close", "volume"]]
    if len(df) < 100:
        raise HTTPException(400, f"Only {len(df)} valid rows found - check the date format / columns")
    step = float(np.median(np.diff(df["t"].to_numpy()))) / 60
    if step < 0.99:
        raise HTTPException(400, "This looks like tick data. Please export 1-minute (or larger) candles.")
    base = min(BASES_MIN, key=lambda x: abs(x - step))
    return df, base

def _sess_day(df):
    loc = pd.to_datetime(df["t"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta(hours=6)
    return (loc.dt.normalize() - pd.Timestamp("1970-01-01")).dt.days.astype(int)

class CsvReq(BaseModel):
    name: str
    text: str
    tz: str = "UTC"
    day: str = "utc"

@app.post("/api/csv")
def api_csv(q: CsvReq):
    if len(q.text) > 80_000_000:
        raise HTTPException(400, "File too large (max ~80 MB). Use a shorter period or a larger timeframe.")
    tz = q.tz if q.tz in CSV_TZ else "UTC"
    df, base = parse_csv(q.text, tz)
    key = re.sub(r"[^a-z0-9_]", "", q.name.lower()) or "file"
    CSVS.pop(key, None)
    CSVS[key] = dict(df=df, base=base, day="ny18" if q.day == "ny18" else "utc")
    while len(CSVS) > 5:
        CSVS.pop(next(iter(CSVS)))
    iso = lambda s: pd.Timestamp(int(s), unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M")
    return dict(key="CSV:" + key, rows=len(df), base=base, first=iso(df["t"].iloc[0]), last=iso(df["t"].iloc[-1]))

def load_csv(key, tf, n, a, b):
    e = CSVS.get(key)
    if not e:
        raise HTTPException(404, f"CSV not loaded: '{key}' is not on the server (the server forgets files when it sleeps). Import the file again.")
    base, want, df = e["base"], TF[tf], e["df"]
    if want < base:
        raise HTTPException(400, f"This file has {base}-minute candles, so you cannot use a smaller timeframe ({tf}). Pick {base}m or larger.")
    if want % base:
        raise HTTPException(400, f"Timeframe {tf} must be a multiple of the file's {base}-minute candles.")
    if want > base:
        g = df.set_index(pd.to_datetime(df["t"], unit="s", utc=True)).drop(columns="t").resample(f"{want}min", origin="start_day").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open"])
        df = g.reset_index(drop=True)
        df.insert(0, "t", ((g.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).astype("int64"))
    if a is not None or b is not None:
        df = df[(df["t"] >= (a / 1000 if a else 0)) & (df["t"] <= (b / 1000 if b else 4e9))]
        df = df.tail(CSV_CAP)
    else:
        df = df.tail(n)
    df = df.reset_index(drop=True)
    if len(df) < 100:
        raise HTTPException(400, f"Only {len(df)} candles in this selection - widen the dates or lower the timeframe.")
    if e["day"] == "ny18":
        df["dk"] = _sess_day(df)
    return df

# ---------------- indicators / signals ----------------
CATALOG = {
    "Price": {"close": 0, "open": 0, "high": 0, "low": 0, "volume": 0},
    "Trend": {"ema": 1, "sma": 1, "supertrend": 1, "vwap": 0, "vwap_h": 0, "vwap_l": 0, "adx": 1, "plus_di": 1, "minus_di": 1, "hh": 1, "ll": 1},
    "Momentum": {"rsi": 1, "macd": 0, "macd_sig": 0, "stoch": 1, "cci": 1, "roc": 1},
    "Volatility": {"atr": 1, "bb_up": 1, "bb_lo": 1, "body_pct": 0, "range_pct": 0},
    "Volume": {"vol_sma": 1},
    "VWAP slope": {"vwap_slope": 1, "vwap_h_slope": 1, "vwap_l_slope": 1},
    "VWAP bands": {"vwap_up1": 0, "vwap_lo1": 0, "vwap_up2": 0, "vwap_lo2": 0, "vwap_up3": 0, "vwap_lo3": 0},
    "Opening range": {"or_high": 3, "or_low": 3},
    "Volume profile": {"vp_poc": 1, "vp_vah": 1, "vp_val": 1},
    "Price action": {"day_open": 0, "day_high": 0, "day_low": 0, "pw_high": 0, "pw_low": 0, "prev_high": 0, "prev_low": 0, "prev_close": 0, "pd_high": 0, "pd_low": 0, "pd_close": 0,
                     "bull_candle": 0, "bear_candle": 0, "bull_engulf": 0, "bear_engulf": 0, "hammer": 0,
                     "shooting_star": 0, "doji": 0, "inside_bar": 0},
    "Time": {"hour": 0, "dow": 0},
}
KIND_FLAG = {k: v for g in CATALOG.values() for k, v in g.items()}
KIND_FLAG["num"] = 2
PATTERNS = ("bull_candle", "bear_candle", "bull_engulf", "bear_engulf", "hammer", "shooting_star", "doji", "inside_bar")

def _tr(df):
    h, l, c = df["high"], df["low"], df["close"]
    return pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)

_VP = {}

def _vp(df, p, bins=100, va=0.7):
    """Volume profile of the previous p days, per day: (POC, VAH, VAL). Volume is spread evenly over each candle's range."""
    key = (len(df), int(df["t"].iat[0]), int(df["t"].iat[-1]), p)
    if key in _VP:
        return _VP[key]
    t, h, l, v = df["t"].to_numpy(), df["high"].to_numpy(), df["low"].to_numpy(), df["volume"].to_numpy()
    ds = np.r_[0, np.flatnonzero(np.diff(_dk(df).to_numpy())) + 1, len(t)]
    poc, vah, val = (np.full(len(t), np.nan) for _ in range(3))
    for j in range(1, len(ds) - 1):
        a, b = ds[max(0, j - p)], ds[j]
        lo, hi = l[a:b].min(), h[a:b].max()
        if hi <= lo:
            continue
        w = (hi - lo) / bins
        i0 = np.clip(((l[a:b] - lo) / w).astype(int), 0, bins - 1)
        i1 = np.clip(((h[a:b] - lo) / w).astype(int), 0, bins - 1)
        share = v[a:b] / (i1 - i0 + 1)
        dd = np.zeros(bins + 1)
        np.add.at(dd, i0, share)
        np.add.at(dd, i1 + 1, -share)
        prof = np.cumsum(dd)[:bins]
        k = int(prof.argmax()); acc, lo_i, hi_i, tot = prof[k], k, k, prof.sum()
        while acc < va * tot and (lo_i > 0 or hi_i < bins - 1):
            up = prof[hi_i + 1] if hi_i < bins - 1 else -1.0
            dn = prof[lo_i - 1] if lo_i > 0 else -1.0
            if up >= dn: hi_i += 1; acc += up
            else: lo_i -= 1; acc += dn
        s, e = ds[j], ds[j + 1]
        poc[s:e], vah[s:e], val[s:e] = lo + (k + .5) * w, lo + (hi_i + 1) * w, lo + lo_i * w
    if len(_VP) > 8:
        _VP.clear()
    _VP[key] = (poc, vah, val)
    return _VP[key]

def _pattern(df, k):
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body, rng = (c - o).abs(), h - l
    lo, up = np.minimum(o, c) - l, h - np.maximum(o, c)
    po, pc = o.shift(), c.shift()
    r = {"bull_candle": c > o, "bear_candle": c < o,
         "bull_engulf": (c > o) & (pc < po) & (c >= po) & (o <= pc),
         "bear_engulf": (c < o) & (pc > po) & (c <= po) & (o >= pc),
         "hammer": (lo >= 2 * body) & (up <= 0.25 * rng) & (rng > 0),
         "shooting_star": (up >= 2 * body) & (lo <= 0.25 * rng) & (rng > 0),
         "doji": (rng > 0) & (body <= 0.1 * rng),
         "inside_bar": (h < h.shift()) & (l > l.shift())}[k]
    return r.astype(float)

def ind(df, k, p, q=None):
    if k in ("open", "high", "low", "close", "volume"):
        return df[k].to_numpy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    p0 = p
    p = max(1, int(p or 14))
    if k == "ema": s = c.ewm(span=p, adjust=False).mean()
    elif k == "sma": s = c.rolling(p).mean()
    elif k == "vol_sma": s = v.rolling(p).mean()
    elif k == "rsi":
        d = c.diff()
        up = d.clip(lower=0).ewm(alpha=1 / p, adjust=False).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1 / p, adjust=False).mean()
        s = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    elif k == "atr":
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        s = tr.ewm(alpha=1 / p, adjust=False).mean()
    elif k == "bb_up": s = c.rolling(p).mean() + 2 * c.rolling(p).std()
    elif k == "bb_lo": s = c.rolling(p).mean() - 2 * c.rolling(p).std()
    elif k == "macd": s = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    elif k == "macd_sig":
        m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        s = m.ewm(span=9, adjust=False).mean()
    elif k == "hh": s = h.rolling(p).max().shift(1)   # highest high of previous p bars
    elif k == "ll": s = l.rolling(p).min().shift(1)
    elif k == "vwap":  # resets every UTC day (or week / month, see vwap_anchor)
        day = _vk(df)
        tp = (h + l + c) / 3
        s = (tp * v).groupby(day).cumsum() / v.groupby(day).cumsum()
    elif k in ("vwap_h", "vwap_l"):  # daily anchored VWAP of the HIGHS / of the LOWS
        s = ((h if k == "vwap_h" else l) * v).groupby(_vk(df)).cumsum() / v.groupby(_vk(df)).cumsum().replace(0, np.nan)
    elif k in ("vwap_slope", "vwap_h_slope", "vwap_l_slope"):  # slope of the daily VWAP: % change over the last p candles of the same day (>0 rising, <0 falling)
        dkx = _vk(df)
        px = (h + l + c) / 3 if k == "vwap_slope" else (h if k == "vwap_h_slope" else l)
        vw = (px * v).groupby(dkx).cumsum() / v.groupby(dkx).cumsum().replace(0, np.nan)
        s = (vw / vw.groupby(dkx).shift(p) - 1) * 100
    elif k.startswith(("vwap_up", "vwap_lo")):  # daily VWAP +/- n volume-weighted standard deviations
        dkx, tp = _vk(df), (h + l + c) / 3
        cv = v.groupby(dkx).cumsum().replace(0, np.nan)
        vw = (tp * v).groupby(dkx).cumsum() / cv
        sd = np.sqrt(((tp * tp * v).groupby(dkx).cumsum() / cv - vw * vw).clip(lower=0))
        s = vw + int(k[-1]) * sd if k.startswith("vwap_up") else vw - int(k[-1]) * sd
    elif k == "stoch":
        s = 100 * (c - l.rolling(p).min()) / (h.rolling(p).max() - l.rolling(p).min()).replace(0, np.nan)
    elif k == "cci":
        tp = (h + l + c) / 3
        dv = tp - tp.rolling(p).mean()
        s = dv / (0.015 * dv.abs().rolling(p).mean().replace(0, np.nan))
    elif k == "roc": s = c.pct_change(p) * 100
    elif k in ("adx", "plus_di", "minus_di"):
        up, dn = h.diff(), -l.diff()
        a = _tr(df).ewm(alpha=1 / p, adjust=False).mean()
        pdi = 100 * pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index).ewm(alpha=1 / p, adjust=False).mean() / a
        mdi = 100 * pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index).ewm(alpha=1 / p, adjust=False).mean() / a
        s = pdi if k == "plus_di" else mdi if k == "minus_di" else (100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).ewm(alpha=1 / p, adjust=False).mean()
    elif k == "supertrend":  # ATR multiplier 3; bullish when close > line
        a = _tr(df).ewm(alpha=1 / p, adjust=False).mean()
        mid = (h + l) / 2
        ub, lb, cl = (mid + 3 * a).to_numpy(), (mid - 3 * a).to_numpy(), c.to_numpy()
        fu, fl, st, up = ub.copy(), lb.copy(), np.full(len(cl), np.nan), True
        for i in range(1, len(cl)):
            fu[i] = ub[i] if (ub[i] < fu[i - 1] or cl[i - 1] > fu[i - 1]) else fu[i - 1]
            fl[i] = lb[i] if (lb[i] > fl[i - 1] or cl[i - 1] < fl[i - 1]) else fl[i - 1]
            if up and cl[i] < fl[i]: up = False
            elif not up and cl[i] > fu[i]: up = True
            st[i] = fl[i] if up else fu[i]
        s = pd.Series(st)
    elif k in ("prev_high", "prev_low", "prev_close"): s = df[k[5:]].shift(1)
    elif k in ("pd_high", "pd_low", "pd_close"):
        day = _dk(df)
        dv = df.groupby(day)[k[3:]].agg({"pd_high": "max", "pd_low": "min", "pd_close": "last"}[k])
        s = day.map(dv.shift(1))
    elif k == "body_pct": s = (c - df["open"]).abs() / df["open"] * 100
    elif k == "range_pct": s = (h - l) / df["open"] * 100
    elif k in PATTERNS: s = _pattern(df, k)
    elif k in ("or_high", "or_low"):  # opening range: p = minutes, q = start hour (UTC, decimal; local time if the strategy sets tz)
        if df.attrs.get("tz"):          # q = LOCAL start hour in that time zone (DST handled), p = minutes
            lt = pd.to_datetime(df["t"], unit="s", utc=True).dt.tz_convert(df.attrs["tz"])
            mins, day = lt.dt.hour * 60 + lt.dt.minute, lt.dt.year * 10000 + lt.dt.month * 100 + lt.dt.day
            qs = float(q or 0) * 60
            ob = (h if k == "or_high" else l).where((mins >= qs) & (mins < qs + (p0 or 30)))
            s = ob.groupby(day).transform("max" if k == "or_high" else "min").where(mins >= qs + (p0 or 30))
        else:
            day = df["t"] // 86400
            ws = day * 86400 + float(q or 0) * 3600
            we = ws + (p0 or 30) * 60
            ob = (h if k == "or_high" else l).where((df["t"] >= ws) & (df["t"] < we))
            s = ob.groupby(day).transform("max" if k == "or_high" else "min").where(df["t"] >= we)
    elif k in ("vp_poc", "vp_vah", "vp_val"):  # previous p days' volume profile
        s = pd.Series(_vp(df, min(p, 30))[("vp_poc", "vp_vah", "vp_val").index(k)], index=df.index)
    elif k == "day_open": s = df["open"].groupby(_dk(df)).transform("first")
    elif k in ("day_high", "day_low"):  # today's high/low so far, excluding the current candle
        g = (h if k == "day_high" else l).groupby(_dk(df))
        s = (g.cummax() if k == "day_high" else g.cummin()).groupby(_dk(df)).shift(1)
    elif k in ("pw_high", "pw_low"):
        wk = (_dk(df) + 3) // 7
        dv = df.groupby(wk)[k[3:]].agg("max" if k == "pw_high" else "min")
        s = wk.map(dv.shift(1))
    elif k == "hour": s = ((df["t"] % 86400) // 3600).astype(float)
    elif k == "dow": s = ((df["t"] // 86400 + 3) % 7).astype(float)
    else:
        raise ValueError(f"unknown indicator {k}")
    return s.to_numpy()

def val(df, o, cache):
    if o["k"] == "num":
        return np.full(len(df), float(o["v"]))
    key = (o["k"], o.get("p"), o.get("q"))
    if key not in cache:
        cache[key] = ind(df, o["k"], o.get("p"), o.get("q"))
    return cache[key]

def rule(df, r, cache):
    a, b, op = val(df, r["l"], cache), val(df, r["r"], cache), r["op"]
    if op == ">": return a > b
    if op == "<": return a < b
    s = (a > b) & (np.roll(a, 1) <= np.roll(b, 1)) if op == "x_up" else (a < b) & (np.roll(a, 1) >= np.roll(b, 1))
    s[0] = False
    return s

def group(df, g, cache):
    rules = g.get("rules") or []
    if not rules:
        return None
    sig = [rule(df, r, cache) for r in rules]
    return np.logical_and.reduce(sig) if g.get("logic", "AND") == "AND" else np.logical_or.reduce(sig)

PANE = {"rsi": "RSI", "stoch": "Stochastic", "cci": "CCI", "roc": "ROC", "macd": "MACD", "macd_sig": "MACD", "adx": "ADX",
        "plus_di": "ADX", "minus_di": "ADX", "atr": "ATR", "body_pct": "Candle %", "range_pct": "Candle %",
        "vwap_slope": "VWAP slope %", "vwap_h_slope": "VWAP slope %", "vwap_l_slope": "VWAP slope %"}
NOPLOT = {"close", "open", "high", "low", "volume", "num", "hour", "dow", "vol_sma"} | set(PATTERNS)

def overlays(df, items, limit=12):
    """Indicator series for the chart: price-scale ones go on the candle chart, oscillators get their own pane."""
    out, seen, t = [], set(), df["t"].tolist()
    for o in items:
        k = o.get("k")
        key = (k, o.get("p"), o.get("q"))
        if k in NOPLOT or k not in KIND_FLAG or key in seen or len(out) >= limit:
            continue
        seen.add(key)
        a = ind(df, k, o.get("p"), o.get("q"))
        label = k.upper() + (f" {o['p']}" if o.get("p") else "") + (f"@{o['q']:g}h" if o.get("q") is not None else "")
        out.append(dict(label=label, k=k, p=o.get("p"), q=o.get("q"), pane=PANE.get(k, "price"),
                        data=[({"time": tt, "value": v} if not nan else {"time": tt})
                              for tt, v, nan in zip(t, np.round(a, 4).tolist(), np.isnan(a).tolist())]))
    return out

def _ov(df, q):
    try:
        ex = [e for e in (q.extra or []) if isinstance(e, dict) and e.get("k") in KIND_FLAG]
        items = [r[sd] for g in GROUPS for r in ((q.strategy.get(g) or {}).get("rules") or []) for sd in ("l", "r")] + ex + [q.strategy[k] for k in ("entry_level_long", "sl_level_long", "entry_level_short", "sl_level_short") if q.strategy.get(k)]
        return overlays(df, items)
    except Exception:
        return []

# ---------------- backtest ----------------
def backtest_pro(df, s):
    """Engine for armed-setup / retest strategies, hedge mode and the extra trade-management options
    (slippage, break-even, trailing stop, partial take-profit, time stop, cool-down, session and daily-loss guards,
    risk-% sizing). Stops and targets fill at their price (stop first; a gap past the stop fills at the open); `_start` lets a segment be tested
    with indicator warm-up before it."""
    if s.get("tz"):                       # exchange time zone for the opening range / time exit (DST handled)
        df = df.copy()
        df.attrs["tz"] = s["tz"]
    cache = {}
    sig = {g: group(df, s.get(g) or {}, cache) for g in GROUPS}
    o, h, l, c, t = (df[k].to_numpy() for k in ("open", "high", "low", "close", "t"))
    dkv, n = _dk(df).to_numpy(), len(df)
    akey = _vk(df).to_numpy()            # the VWAP restarts when this changes (a day by default)
    hour_a, dow_a = (t % 86400) // 3600, ((t // 86400) + 3) % 7
    after_x = None                        # time exit: from this local clock time on, positions are closed and no new entry is taken
    if s.get("exit_time"):
        hh_, mm_ = (str(s["exit_time"]) + ":0").split(":")[:2]
        lt_ = pd.to_datetime(t, unit="s", utc=True).tz_convert(s.get("tz") or "UTC")
        after_x = np.asarray(lt_.hour * 60 + lt_.minute) >= int(hh_) * 60 + int(mm_)
    mode = s.get("direction", "long")
    use = {1: mode in ("long", "both"), -1: mode in ("short", "both")}
    sl, tp = float(s.get("sl_pct") or 0) / 100, float(s.get("tp_pct") or 0) / 100
    fee, cap0 = float(s.get("fee_pct") or 0) / 100, float(s.get("capital") or 10000)
    lev = float(s.get("leverage") or 1)
    size = float(s.get("size_pct") or 100) / 100 * lev
    rr, sl_candle, entry_break = float(s.get("rr") or 1), s.get("sl_mode") == "candle", s.get("entry_mode") == "break"
    max_slw, min_slw = float(s.get("max_sl_pct") or 0), float(s.get("min_sl_pct") or 0)      # skip trades whose stop is wider / tighter than this % of the entry price
    sl_atr_m = float(s.get("sl_atr") or 1.5) if s.get("sl_mode") == "atr" else 0.0      # ATR stop: distance = sl_atr x ATR of the signal candle
    atr_sl = ind(df, "atr", int(s.get("atr_p") or 14), None) if sl_atr_m else None
    stop_tp, max_td, max_sl = bool(s.get("stop_after_tp")), int(s.get("max_trades_day") or 0), int(s.get("max_sl_day") or 0)
    hedge, no_wk, cancel_opp = bool(s.get("hedge")), bool(s.get("no_weekend")), bool(s.get("arm_cancel"))
    slip = float(s.get("slip_pct") or 0) / 100
    be_r, be_off = float(s.get("be_r") or 0), float(s.get("be_off") or 0)
    trail_r, trail_atr, trail_act = float(s.get("trail_r") or 0), float(s.get("trail_atr") or 0), float(s.get("trail_act_r") or 0)
    atr = ind(df, "atr", 14, None) if trail_atr else None
    max_bars, cool = int(s.get("max_bars") or 0), int(s.get("cooldown") or 0)
    ptp_r, ptp_frac, ptp_be = float(s.get("ptp_r") or 0), float(s.get("ptp_pct") or 50) / 100, bool(s.get("ptp_be", True))
    risk_pct = float(s.get("risk_pct") or 0) / 100
    risk_amt = float(s.get("risk_amt") or 0)
    hf, ht = s.get("hours_from"), s.get("hours_to")
    sess = None if hf is None or ht is None or int(hf) == int(ht) else (int(hf), int(ht))
    days_ok = {int(x) for x in str(s.get("days_allowed") or "") if x.isdigit()} or None
    mdl, dpt, mcl = float(s.get("max_daily_loss_pct") or 0), float(s.get("daily_profit_pct") or 0), int(s.get("max_consec_losses_day") or 0)
    start = max(1, int(s.get("_start") or 1))
    lvl = {1: val(df, s["entry_level_long"], cache) if s.get("entry_level_long") else None, -1: val(df, s["entry_level_short"], cache) if s.get("entry_level_short") else None}
    slv = {1: val(df, s["sl_level_long"], cache) if s.get("sl_level_long") else None, -1: val(df, s["sl_level_short"], cache) if s.get("sl_level_short") else None}
    arm, esig, xsig = {1: sig["arm_long"], -1: sig["arm_short"]}, {1: sig["entry_long"], -1: sig["entry_short"]}, {1: sig["exit_long"], -1: sig["exit_short"]}
    eq, equity, trades = cap0, np.full(n, cap0), []
    P, state, trig = {1: None, -1: None}, {1: 0, -1: 0}, {1: None, -1: None}
    cnt, tcount, last_exit, day_eq, intra = dict(sl=0, tp=False, consec=0), {}, -10 ** 9, cap0, -1

    def close(sd, i, px, why, slipx=True):
        nonlocal eq, last_exit, intra
        p = P[sd]
        fpx = px * (1 - sd * slip) if (slip and slipx) else px
        gross = sd * p["qty"] * (fpx - p["ent"])
        fx = fee * p["qty"] * fpx
        eq += gross - fx
        pnl = p["rp"] + gross - fx - p["fees"]
        trades.append(dict(side="long" if sd > 0 else "short", t0=int(t[p["ei"]]), t1=int(t[i]), entry=float(p["ent"]), exit=float(fpx),
                           pnl=float(pnl), pct=float(pnl / (p["qty0"] * p["ent"]) * 100), ret=float(pnl / p["eq0"]), why=why))
        P[sd], last_exit = None, i
        if why in ("sl", "tp", "be", "trail"):
            intra = i                       # a stop/target was hit inside this candle
        if why == "sl": cnt["sl"] += 1
        elif why == "tp": cnt["tp"] = True
        cnt["consec"] = cnt["consec"] + 1 if pnl <= 0 else 0

    def check(sd, i):
        p = P[sd]
        why = "trail" if p["tr"] else "be" if p["be"] else "sl"
        first = p["ei"] == i
        sl_ok = tp_ok = True
        if first:        # entry candle: only count a stop/target the candle's OHLC path can reach AFTER the entry (O-L-H-C if bullish, O-H-L-C if bearish)
            bull, e = c[i] >= o[i], p["ent"]
            low_after, high_after = (not bull) or e <= o[i], bull or e >= o[i]
            sl_ok, tp_ok = (low_after, high_after) if sd > 0 else (high_after, low_after)
        if sd > 0:
            if sl_ok and p["sl"] is not None and l[i] <= p["sl"]: close(sd, i, p["sl"] if first else min(p["sl"], o[i]), why)   # gap down: fill at the open
            elif tp_ok and p["tp"] is not None and h[i] >= p["tp"]: close(sd, i, p["tp"] if first else max(p["tp"], o[i]), "tp", False)
        else:
            if sl_ok and p["sl"] is not None and h[i] >= p["sl"]: close(sd, i, p["sl"] if first else max(p["sl"], o[i]), why)
            elif tp_ok and p["tp"] is not None and l[i] <= p["tp"]: close(sd, i, p["tp"] if first else min(p["tp"], o[i]), "tp", False)

    def manage(sd, i):                       # runs at the END of candle i; new stop applies from the next candle
        nonlocal eq
        p = P[sd]
        R = p["risk"]
        p["ext"] = max(p["ext"], h[i]) if sd > 0 else min(p["ext"], l[i])
        if not R or p["sl"] is None:
            return
        best = sd * (p["ext"] - p["ent"])
        if ptp_r and not p["ptp"] and best >= ptp_r * R:
            q, lvl_px = p["qty0"] * ptp_frac, p["ent"] + sd * ptp_r * R
            g, fx = sd * q * (lvl_px - p["ent"]), fee * q * lvl_px
            eq += g - fx
            p["rp"] += g; p["fees"] += fx; p["qty"] -= q; p["ptp"] = True
            if ptp_be:
                p["sl"], p["be"] = (max(p["sl"], p["ent"]) if sd > 0 else min(p["sl"], p["ent"])), True
        if be_r and not p["be"] and best >= be_r * R:
            lock = p["ent"] + sd * be_off * R
            p["sl"], p["be"] = (max(p["sl"], lock) if sd > 0 else min(p["sl"], lock)), True
        if (trail_r or trail_atr) and best >= trail_act * R:
            dist = trail_r * R if trail_r else trail_atr * atr[i]
            if dist == dist:
                ns = max(p["sl"], p["ext"] - dist) if sd > 0 else min(p["sl"], p["ext"] + dist)
                if ns != p["sl"]:
                    p["sl"], p["tr"] = ns, True

    def can(sd):
        return P[sd] is None and (hedge or (P[1] is None and P[-1] is None))

    def enter(sd, px, slp, i, day, lvl_sl=False):
        nonlocal eq
        if atr_sl is not None:
            a_ = atr_sl[i - 1]
            if not (a_ == a_) or a_ <= 0:
                return
            slp, lvl_sl = px - sd * sl_atr_m * a_, True
        if sl_candle or lvl_sl:
            risk = abs(px - slp)
            if risk <= 0 or (sd > 0 and slp >= px) or (sd < 0 and slp <= px):
                return          # SL on the wrong side of entry (gap through the level): skip the trade
            sl_px, tp_px = slp, px + sd * rr * risk
        else:
            sl_px, tp_px = (px * (1 - sd * sl) if sl else None), (px * (1 + sd * tp) if tp else None)
            risk = abs(px - sl_px) if sl_px is not None else None
        if risk and ((max_slw and risk / px * 100 > max_slw) or (min_slw and risk / px * 100 < min_slw)):
            return                  # stop wider / tighter than the limits set by the user: skip the trade
        fill = px * (1 + sd * slip)
        want = risk_amt or eq * risk_pct      # a fixed amount wins over risk %
        qty = min(want / risk, eq * lev / fill) if (want and risk) else eq * size / fill
        P[sd] = dict(ent=fill, qty=qty, qty0=qty, sl=sl_px, tp=tp_px, ei=i, eq0=eq, risk=risk, rp=0.0, fees=fee * qty * fill,
                     be=False, tr=False, ptp=False, ext=fill)
        eq -= fee * qty * fill
        tcount[day] = tcount.get(day, 0) + 1

    for i in range(start, n):
        if eq <= 0:
            equity[i:] = 0
            break
        day = int(dkv[i])
        if i == start or day != dkv[i - 1]:                     # new trading day
            cnt["sl"], cnt["tp"], cnt["consec"], day_eq = 0, False, 0, eq
            if i == start or akey[i] != akey[i - 1]:            # armed setups are cancelled only when the VWAP restarts (daily / weekly / monthly)
                for sd in (1, -1):
                    if arm[sd] is not None:
                        state[sd] = 0
        for sd in (1, -1):                                      # exit rules (at the open)
            if P[sd] and xsig[sd] is not None and xsig[sd][i - 1]:
                close(sd, i, o[i], "signal")
        if after_x is not None and after_x[i]:                  # time exit at the open of the first candle at / after the exit time
            for sd in (1, -1):
                if P[sd]:
                    close(sd, i, o[i], "time")
        for sd in (1, -1):                                      # SL / TP of trades opened on earlier candles
            if P[sd] and P[sd]["ei"] < i:
                check(sd, i)
        dpnl = (eq - day_eq) / day_eq * 100
        allowed = (not (no_wk and (day + 3) % 7 >= 5) and not (stop_tp and cnt["tp"]) and not (max_sl and cnt["sl"] >= max_sl)
                   and not (max_td and tcount.get(day, 0) >= max_td) and not (cool and i - last_exit <= cool)
                   and (sess is None or ((sess[0] <= hour_a[i] < sess[1]) if sess[0] < sess[1] else (hour_a[i] >= sess[0] or hour_a[i] < sess[1])))
                   and (days_ok is None or dow_a[i] in days_ok) and not (mdl and dpnl <= -mdl) and not (dpt and dpnl >= dpt)
                   and not (mcl and cnt["consec"] >= mcl) and not (after_x is not None and (after_x[i] or after_x[i - 1])))   # no entry from the exit time on, and none from a signal that formed after it
        blk = (not hedge) and intra == i       # one position at a time: no NEW ENTRY on the candle that just hit a stop/target (setups still keep tracking)
        for sd in (1, -1):
            if not use[sd]:
                continue
            if arm[sd] is not None and lvl[sd] is not None:     # armed -> wait for a RETEST of a level (any time that day)
                if allowed:
                    if state[sd] == 0:
                        if arm[sd][i]:
                            state[sd] = 1
                    else:
                        L = lvl[sd][i - 1]                       # level as known at the previous candle (no look-ahead)
                        if L == L and ((l[i] <= L) if sd > 0 else (h[i] >= L)) and can(sd) and not blk:
                            S_ = slv[sd][i - 1] if slv[sd] is not None else float("nan")
                            if S_ == S_:
                                enter(sd, min(o[i], L) if sd > 0 else max(o[i], L), S_, i, day, True)
                            state[sd] = 0
                continue
            if arm[sd] is not None:                             # armed setup machine
                st = state[sd]
                if allowed:
                    if st == 0:
                        if arm[sd][i]:
                            state[sd] = 1
                    elif st == 1:
                        if esig[sd] is None or esig[sd][i]:     # trigger candle
                            trig[sd], state[sd] = (h[i], l[i], i), 2
                    else:                                       # candle after the trigger: must break it
                        th, tl, tb = trig[sd]
                        if (h[i] > th) if sd > 0 else (l[i] < tl):
                            if can(sd) and not blk:
                                enter(sd, max(th, o[i]) if sd > 0 else min(tl, o[i]), tl if sd > 0 else th, i, day)
                            state[sd] = 0
                if state[sd] == 2 and i > trig[sd][2]:          # setup is valid for ONE candle only
                    state[sd] = 0
                    if allowed and arm[sd][i]:
                        state[sd] = 1
            elif allowed and not blk and esig[sd] is not None and esig[sd][i - 1] and can(sd):
                lvl_sl = slv[sd] is not None                    # stop at a level (e.g. opening range low); take-profit = rr x risk
                slp = slv[sd][i - 1] if lvl_sl else (l[i - 1] if sd > 0 else h[i - 1])
                if slp == slp:
                    if not entry_break:
                        enter(sd, o[i], slp, i, day, lvl_sl)
                    elif sd > 0 and h[i] > h[i - 1]:
                        enter(sd, max(o[i], h[i - 1]), slp, i, day, lvl_sl)
                    elif sd < 0 and l[i] < l[i - 1]:
                        enter(sd, min(o[i], l[i - 1]), slp, i, day, lvl_sl)
        if cancel_opp:                                          # the other side's setup becomes valid -> this side's setup is cancelled
            for sd in (1, -1):
                if arm[-sd] is not None and arm[-sd][i] and state[sd] != 0:
                    state[sd] = 0
        for sd in (1, -1):                                      # the entry candle itself can hit SL / TP (SL first)
            if P[sd] and P[sd]["ei"] == i:
                check(sd, i)
        for sd in (1, -1):                                      # trade management + time stop at the candle close
            if P[sd] and P[sd]["ei"] < i:
                manage(sd, i)
            if P[sd] and max_bars and i - P[sd]["ei"] + 1 >= max_bars:
                close(sd, i, c[i], "time")
        equity[i] = eq + sum(sd * P[sd]["qty"] * (c[i] - P[sd]["ent"]) for sd in (1, -1) if P[sd])
    for sd in (1, -1):
        if P[sd]:
            close(sd, n - 1, c[n - 1], "end")
    equity[-1] = eq
    return equity, trades, cap0

PRO_KEYS = ("hedge", "arm_cancel", "no_weekend", "max_sl_day", "exit_time", "sl_level_long", "sl_level_short", "entry_level_long", "entry_level_short", "slip_pct", "be_r", "trail_r", "trail_atr", "max_bars",
            "cooldown", "ptp_r", "risk_pct", "risk_amt", "hours_from", "hours_to", "days_allowed", "max_daily_loss_pct", "daily_profit_pct", "max_consec_losses_day")

def backtest(df, s):
    if s.get("vwap_anchor") in ("week", "month") and df.attrs.get("vwap_anchor") != s["vwap_anchor"]:
        df = df.copy()
        df.attrs["vwap_anchor"] = s["vwap_anchor"]
    if s.get("sl_mode") == "atr" or (s.get("arm_long") or {}).get("rules") or (s.get("arm_short") or {}).get("rules") or any(s.get(k) is not None and s.get(k) is not False and s.get(k) != "" for k in PRO_KEYS):
        return backtest_pro(df, s)
    cache = {}
    sig = {g: group(df, s.get(g) or {}, cache) for g in GROUPS}
    mode = s.get("direction", "long")
    o, h, l, c, t = (df[k].to_numpy() for k in ("open", "high", "low", "close", "t"))
    n = len(df)
    sl = float(s.get("sl_pct") or 0) / 100
    tp = float(s.get("tp_pct") or 0) / 100
    fee = float(s.get("fee_pct") or 0) / 100
    cap0 = float(s.get("capital") or 10000)
    size = float(s.get("size_pct") or 100) / 100 * float(s.get("leverage") or 1)
    eq, pos, ent, qty, ei = cap0, 0, 0.0, 0.0, 0
    eq0 = cap0
    entry_break, sl_candle = s.get("entry_mode") == "break", s.get("sl_mode") == "candle"
    max_slw, min_slw = float(s.get("max_sl_pct") or 0), float(s.get("min_sl_pct") or 0)      # skip trades whose stop is wider / tighter than this % of the entry price
    rr = float(s.get("rr") or 1)
    stop_tp, max_td = bool(s.get("stop_after_tp")), int(s.get("max_trades_day") or 0)
    blocked, tcount, sl_px, tp_px = -1, {}, None, None
    dkv = _dk(df).to_numpy()
    equity, trades = np.full(n, cap0), []

    def close(i, px, why):
        nonlocal eq, pos, blocked
        gross = pos * qty * (px - ent)
        eq += gross - fee * qty * px
        pnl = gross - fee * qty * (ent + px)
        trades.append(dict(side="long" if pos > 0 else "short", t0=int(t[ei]), t1=int(t[i]),
                           entry=float(ent), exit=float(px), pnl=float(pnl), pct=float(pnl / (qty * ent) * 100), ret=float(pnl / eq0), why=why))
        pos = 0
        if why == "tp" and stop_tp:
            blocked = int(dkv[i])

    for i in range(max(1, int(s.get("_start") or 1)), n):
        if eq <= 0:
            equity[i:] = 0
            break
        el, es, xl, xs = sig["entry_long"], sig["entry_short"], sig["exit_long"], sig["exit_short"]
        wl = el is not None and mode in ("long", "both") and bool(el[i - 1])
        ws = es is not None and mode in ("short", "both") and bool(es[i - 1])
        rev = not entry_break
        if pos > 0 and ((xl is not None and xl[i - 1]) or (rev and ws and not wl)):
            close(i, o[i], "signal")
        elif pos < 0 and ((xs is not None and xs[i - 1]) or (rev and wl and not ws)):
            close(i, o[i], "signal")
        day = int(dkv[i])
        if pos == 0 and (wl or ws) and day != blocked and not (max_td and tcount.get(day, 0) >= max_td):
            side, px = 0, o[i]
            if not entry_break:
                side = 1 if wl else -1
            elif wl and h[i] > h[i - 1]:      # long: next candle breaks the signal candle high
                side, px = 1, max(o[i], h[i - 1])
            elif ws and l[i] < l[i - 1]:      # short: next candle breaks the signal candle low
                side, px = -1, min(o[i], l[i - 1])
            if side:
                if sl_candle:
                    sl_px = l[i - 1] if side > 0 else h[i - 1]
                    if (side > 0 and sl_px >= px) or (side < 0 and sl_px <= px):
                        side = 0        # SL on the wrong side of entry (gap): skip the trade
                    else:
                        tp_px = px + side * rr * abs(px - sl_px)
                else:
                    sl_px = px * (1 - side * sl) if sl else None
                    tp_px = px * (1 + side * tp) if tp else None
                if side and sl_px is not None and ((max_slw and abs(px - sl_px) / px * 100 > max_slw) or (min_slw and abs(px - sl_px) / px * 100 < min_slw)):
                    side = 0            # stop wider / tighter than the limits set by the user: skip the trade
            if side:
                pos, ent, ei = side, px, i
                tcount[day] = tcount.get(day, 0) + 1
                eq0 = eq
                qty = eq * size / ent
                eq -= fee * qty * ent
        if pos:
            first, sl_ok, tp_ok = ei == i, True, True
            if first:    # entry candle: only count a stop/target the candle's OHLC path can reach AFTER the entry
                bull = c[i] >= o[i]
                low_after, high_after = (not bull) or ent <= o[i], bull or ent >= o[i]
                sl_ok, tp_ok = (low_after, high_after) if pos > 0 else (high_after, low_after)
            if pos > 0:
                if sl_ok and sl_px is not None and l[i] <= sl_px: close(i, sl_px if first else min(sl_px, o[i]), "sl")
                elif tp_ok and tp_px is not None and h[i] >= tp_px: close(i, tp_px if first else max(tp_px, o[i]), "tp")
            else:
                if sl_ok and sl_px is not None and h[i] >= sl_px: close(i, sl_px if first else max(sl_px, o[i]), "sl")
                elif tp_ok and tp_px is not None and l[i] <= tp_px: close(i, tp_px if first else min(tp_px, o[i]), "tp")
        equity[i] = eq + (pos * qty * (c[i] - ent) if pos else 0)
    if pos:
        close(n - 1, c[n - 1], "end")
        equity[-1] = eq
    return equity, trades, cap0

def _streak(trades, win):
    """Longest run of consecutive winning (or losing) trades and the P&L of that run."""
    best, cur, tot = (0, 0.0), 0, 0.0
    for x in trades:
        if (x["pnl"] > 0) == win:
            cur, tot = cur + 1, tot + x["pnl"]
            if cur > best[0]:
                best = (cur, tot)
        else:
            cur, tot = 0, 0.0
    return best

def streak_runs(trades, top=10):
    """The longest runs of consecutive winning / losing trades (in closing order) with dates and P&L."""
    runs, cur = {True: [], False: []}, None
    for x in trades:
        w = x["pnl"] > 0
        if cur and cur["w"] == w:
            cur["n"] += 1; cur["pnl"] += x["pnl"]; cur["t1"] = x["t1"]; cur["sl"] += x["why"] == "sl"; cur["tp"] += x["why"] == "tp"
        else:
            if cur:
                runs[cur["w"]].append(cur)
            cur = dict(w=w, n=1, t0=x["t0"], t1=x["t1"], pnl=x["pnl"], sl=int(x["why"] == "sl"), tp=int(x["why"] == "tp"))
    if cur:
        runs[cur["w"]].append(cur)
    fmt = lambda L: [dict(n=r["n"], t0=r["t0"], t1=r["t1"], pnl=round(r["pnl"], 2), sl=r["sl"], tp=r["tp"])
                     for r in sorted(L, key=lambda r: (-r["n"], -abs(r["pnl"])))[:top]]
    return dict(wins=fmt(runs[True]), losses=fmt(runs[False]))

def metrics(df, equity, trades, tf, cap0):
    (mws, mws_pnl), (mls, mls_pnl) = _streak(trades, True), _streak(trades, False)
    r = np.diff(equity) / np.where(equity[:-1] == 0, np.nan, equity[:-1])
    sd = np.nanstd(r)
    sharpe = float(np.nanmean(r) / sd * math.sqrt(525600 / TF[tf])) if sd > 0 else 0.0
    w = [x["pnl"] for x in trades if x["pnl"] > 0]
    ls = [x["pnl"] for x in trades if x["pnl"] <= 0]
    pf = sum(w) / abs(sum(ls)) if ls and sum(ls) != 0 else (999.0 if w else 0.0)
    dd = float((equity / np.maximum.accumulate(equity) - 1).min()) * 100
    wp = [x["pct"] for x in trades if x["pnl"] > 0]
    lp = [abs(x["pct"]) for x in trades if x["pnl"] <= 0]
    aw = float(np.mean(wp)) if wp else 0.0
    al = float(np.mean(lp)) if lp else 0.0
    rr = aw / al if al > 0 else 0.0
    rets = np.array([x["ret"] for x in trades]) if trades else np.array([0.0])
    sqn = float(rets.mean() / rets.std() * math.sqrt(len(rets))) if len(rets) > 1 and rets.std() > 0 else 0.0
    corr = float(np.corrcoef(np.arange(len(equity)), equity)[0, 1]) if len(equity) > 2 and equity.std() > 0 else 0.0
    cl = df["close"].to_numpy()
    slope = slr2 = 0.0                       # equity slope: trend growth per month from a straight-line fit of log(equity) over time, and how straight that line is (R2)
    try:
        td = (df["t"].to_numpy(dtype=float)[:len(equity)] - float(df["t"].iloc[0])) / 86400
        okk = equity > 0
        if len(td) == len(equity) and okk.sum() > 3 and td[okk].std() > 0:
            ly = np.log(equity[okk] / cap0)
            b = float(np.polyfit(td[okk], ly, 1)[0])
            slope = (math.exp(b * 30.4375) - 1) * 100
            slr2 = float(np.corrcoef(td[okk], ly)[0, 1] ** 2) if ly.std() > 0 else 0.0
    except Exception:
        pass
    return dict(slope=round(slope, 2), slr2=round(slr2, 3), sqn=round(sqn, 2), stab=round(corr * abs(corr), 3), exp=round(float(rets.mean() * 100), 3) if trades else 0.0,
                ret=round(float((equity[-1] / cap0 - 1) * 100), 2), bh=round(float((cl[-1] / cl[0] - 1) * 100), 2),
                dd=round(dd, 2), win=round(len(w) / len(trades) * 100, 1) if trades else 0.0,
                pf=round(min(pf, 999.0), 2), sharpe=round(sharpe, 2), trades=len(trades),
                avg=round(float(np.mean([x["pct"] for x in trades])), 3) if trades else 0.0,
                final=round(float(equity[-1]), 2), rr=round(rr, 2), aw=round(aw, 2), al=round(al, 2), nw=len(w), mws=mws, mws_pnl=round(mws_pnl, 2), mls=mls, mls_pnl=round(mls_pnl, 2))

# ---------------- api ----------------
class Req(BaseModel):
    symbol: str
    interval: str = "1h"
    candles: int = 3000
    strategy: dict
    start: str = ""
    end: str = ""
    extra: list = []

class OptReq(Req):
    params: list[dict]
    metric: str = "return_dd"
    min_trades: int = 10
    oos_pct: float = 0.0
    max_dd: float = 0.0
    min_pf: float = 0.0
    mode: str = "grid"
    samples: int = 0

def _dates(q):
    if not (q.start or q.end):
        return None, None
    try:
        a = int(pd.Timestamp(q.start, tz="UTC").timestamp() * 1000) if q.start else None
        b = int((pd.Timestamp(q.end, tz="UTC").timestamp() + 86400) * 1000) - 1 if q.end else None
    except Exception:
        raise HTTPException(400, "Bad date - use the date picker")
    return a, b

def prep(q):
    df = _prep_raw(q)
    a = (q.strategy or {}).get("vwap_anchor") if isinstance(q.strategy, dict) else None
    if a in ("week", "month"):
        df = df.copy()
        df.attrs["vwap_anchor"] = a
    return df

def _prep_raw(q):
    q.interval = {"60m": "1h", "240m": "4h", "1440m": "1d", "h": "1h", "hour": "1h", "d": "1d", "day": "1d", "daily": "1d"}.get(
        q.interval.strip().lower(), q.interval.strip().lower())
    raw = re.sub(r"[^A-Z0-9]", "", q.symbol.upper())
    a, b = _dates(q)
    if q.symbol.strip().upper().startswith("CSV:"):           # imported file
        if q.interval not in TF:
            raise HTTPException(400, f"Bad timeframe '{q.interval}'")
        return load_csv(re.sub(r"[^a-z0-9_]", "", q.symbol.strip()[4:].lower()), q.interval, max(200, min(q.candles, CSV_CAP)), a, b)
    if raw in YF:                                             # NQ, S&P 500 (ES), Gold
        if q.interval not in TF:
            raise HTTPException(400, f"Bad timeframe '{q.interval}'")
        return load_yahoo(YF[raw], q.interval, max(200, min(q.candles, CAP)), a, b)
    sym = raw
    if sym and len(sym) <= 5 and not sym.endswith(("USDT", "USDC", "BTC")):
        sym += "USDT"                                         # "BTC" -> BTCUSDT
    if q.interval not in TF or not re.fullmatch(r"[A-Z0-9]{5,20}", sym):
        raise HTTPException(400, f"Bad symbol or interval (got symbol='{q.symbol}', interval='{q.interval}'). Use a pair like BTCUSDT (or NQ, ES, GOLD) and a timeframe like 1h")
    if a is not None or b is not None:
        return load_range(sym, q.interval, a, b)
    return load(sym, q.interval, max(200, min(q.candles, CAP)))

@app.post("/api/backtest")
def api_backtest(q: Req):
    df = prep(q)
    try:
        equity, trades, cap0 = backtest(df, q.strategy)
    except Exception as e:
        raise HTTPException(400, f"Strategy error: {e!r}")
    t = df["t"].tolist()
    return dict(
        candles=[dict(time=a, open=b, high=c, low=d, close=e) for a, b, c, d, e in zip(t, df["open"].tolist(), df["high"].tolist(), df["low"].tolist(), df["close"].tolist())],
        equity=[dict(time=a, value=v) for a, v in zip(t, np.round(equity, 2).tolist())],
        trades=trades, metrics=metrics(df, equity, trades, q.interval, cap0), overlays=_ov(df, q), streaks=streak_runs(trades))

def run_segment(df, s, a, b, tf, warm=500):
    """Backtest only candles a..b-1, using up to `warm` earlier candles so indicators are already 'warmed up'."""
    w0 = max(0, a - warm)
    sub = df.iloc[w0:b].reset_index(drop=True)
    r0 = a - w0                                   # first candle of the segment inside `sub`
    s2 = dict(s)
    s2["_start"] = max(1, r0)
    eq, tr, cap0 = backtest(sub, s2)
    seg = sub.iloc[r0:].reset_index(drop=True)
    return dict(m=metrics(seg, eq[r0:], tr, tf, cap0), tr=tr, eq=eq[r0:] / cap0, t=seg["t"].to_numpy())

def _cum(trades, t0, offset=0.0):
    pts, c = [dict(time=int(t0), value=round(offset, 2))], offset
    for x in sorted(trades, key=lambda x: x["t1"]):
        c += x["pnl"]
        if pts[-1]["time"] == int(x["t1"]):
            pts[-1]["value"] = round(c, 2)
        else:
            pts.append(dict(time=int(x["t1"]), value=round(c, 2)))
    return pts

def oos_verdict(mi, mo):
    if mo["trades"] < 10:
        return "few", f"Only {mo['trades']} trades out-of-sample - too few to judge. Use more data or a smaller OOS % ."
    if mo["ret"] <= 0:
        return "fail", "Loses money out-of-sample - the in-sample result did not hold up (likely over-fitted)."
    ratio = mo["pf"] / mi["pf"] if mi["pf"] > 0 else 0
    if ratio >= 0.8:
        return "robust", "Holds up: out-of-sample profit factor is close to in-sample."
    if ratio >= 0.5:
        return "weaker", "Profitable out-of-sample but clearly weaker than in-sample - treat with caution."
    return "overfit", "Out-of-sample is much weaker than in-sample - likely over-fitted."

class OosReq(Req):
    oos_pct: float = 30.0
    split_date: str = ""

@app.post("/api/oos")
def api_oos(q: OosReq):
    df = prep(q)
    n, tt = len(df), df["t"].to_numpy()
    if q.split_date:
        try:
            k = int(np.searchsorted(tt, int(pd.Timestamp(q.split_date, tz="UTC").timestamp())))
        except Exception:
            raise HTTPException(400, "Bad split date")
    else:
        k = int(n * (1 - max(5.0, min(q.oos_pct, 80.0)) / 100))
    if k < 200 or n - k < 100:
        raise HTTPException(400, f"Not enough candles in one part (in-sample {k}, out-of-sample {n - k}). Use more candles or change the split.")
    try:
        ri, ro = run_segment(df, q.strategy, 0, k, q.interval), run_segment(df, q.strategy, k, n, q.interval)
    except Exception as e:
        raise HTTPException(400, f"Strategy error: {e!r}")
    mi, mo = ri["m"], ro["m"]
    kind, text = oos_verdict(mi, mo)
    pc = lambda m, cnt: m["ret"] / cnt
    eff = round(pc(mo, n - k) / pc(mi, k) * 100, 1) if mi["ret"] > 0 else None     # return per candle: OOS vs IS
    last_is = sum(x["pnl"] for x in ri["tr"])
    return dict(split_t=int(tt[k]), n_is=k, n_oos=n - k, is_from=int(tt[0]), is_to=int(tt[k - 1]), oos_from=int(tt[k]), oos_to=int(tt[-1]),
                **{"is": mi, "oos": mo}, verdict=dict(kind=kind, text=text, efficiency=eff,
                pf_ratio=round(mo["pf"] / mi["pf"], 2) if mi["pf"] > 0 else None),
                curve_is=_cum(ri["tr"], tt[0]), curve_oos=_cum(ro["tr"], tt[k], last_is))

def set_path(d, path, v):
    a = path.split(".")
    for k in a[:-1]:
        d = d[int(k)] if isinstance(d, list) else d[k]
    if isinstance(d, list): d[int(a[-1])] = v
    else: d[a[-1]] = v

INTKEYS = {"max_bars", "cooldown", "hours_from", "hours_to", "max_trades_day", "max_sl_day", "max_consec_losses_day"}

def _fmt(p, v):
    return int(round(v)) if p["path"].endswith(".p") or p["path"] in INTKEYS else round(float(v), 4)

def _score(m, metric):
    return {"return": m["ret"], "sharpe": m["sharpe"], "pf": m["pf"], "win": m["win"], "exp": m["exp"], "sqn": m["sqn"],
            "stab": m["stab"], "slope": m["slope"]}.get(metric, m["ret"] / max(abs(m["dd"]), 1))

def _apply(base, params, vals):
    s = copy.deepcopy(base)
    for p, v in zip(params, vals):
        set_path(s, p["path"], v)
    return s

def _ranges(params):
    try:
        return [np.arange(p["start"], p["end"] + p["step"] / 2, p["step"]) for p in params]
    except Exception:
        raise HTTPException(400, "Bad parameter range")

def _idxs(ranges, mode, samples, lim, strict):
    L = [len(r) for r in ranges]
    total = math.prod(L)
    if mode == "random":                                     # random search: a sample of all combinations
        size = int(min(total, lim, samples if samples > 0 else lim))
        picks = np.random.default_rng(1).choice(total, size=size, replace=False)
        return total, [tuple(int(x) for x in np.unravel_index(int(p), L)) for p in picks]
    if strict and total > lim:
        raise HTTPException(400, f"{total} combinations - the limit for this much data is {lim}. Reduce the range, increase the step, use Random search, or use fewer candles.")
    return total, list(itertools.product(*[range(k) for k in L]))

def _run_combos(df, q, params, ranges, idxs):
    out = []
    for idx in idxs:
        vals = [_fmt(p, r[i]) for p, r, i in zip(params, ranges, idx)]
        try:
            eq, tr, cap0 = backtest(df, _apply(q.strategy, params, vals))
        except Exception as e:
            raise HTTPException(400, f"Strategy error: {e!r}")
        m = metrics(df, eq, tr, q.interval, cap0)
        if m["trades"] < q.min_trades or (q.max_dd and m["dd"] < -q.max_dd) or (q.min_pf and m["pf"] < q.min_pf):
            continue
        out.append(dict(idx=idx, params=vals, m=m, score=_score(m, q.metric)))
    out.sort(key=lambda x: -x["score"])
    return out

@app.post("/api/optimize")
def api_optimize(q: OptReq):
    full = prep(q)
    if not q.params:
        raise HTTPException(400, "Add at least one parameter")
    k = int(len(full) * (1 - max(5.0, min(q.oos_pct, 60.0)) / 100)) if q.oos_pct > 0 else None
    df = full.iloc[:k].reset_index(drop=True) if k else full
    ranges = _ranges(q.params)
    lim = max(20, min(1500, 6_000_000 // len(df)))      # fewer combos when there is a lot of data
    total, idxs = _idxs(ranges, q.mode, q.samples, lim, True)
    L = [len(r) for r in ranges]
    two = len(q.params) == 2 and q.mode != "random"
    out = _run_combos(df, q, q.params, ranges, idxs)
    res = dict(total=total, tested=len(idxs), kept=len(out), results=[{k_: v for k_, v in r.items() if k_ != "idx"} for r in out[:30]])
    if k:                                                # validate the best results on the untouched out-of-sample part
        res["split"] = dict(is_candles=k, oos_candles=len(full) - k, split_t=int(full["t"].iloc[k]))
        for r in res["results"]:
            mo = run_segment(full, _apply(q.strategy, q.params, r["params"]), k, len(full), q.interval)["m"]
            r["oos"] = mo
            r["holds"] = bool(mo["trades"] >= 5 and mo["ret"] > 0 and (r["m"]["pf"] <= 0 or mo["pf"] >= 0.7 * r["m"]["pf"]))
    if two and out:  # plateau analysis: average score of each 3x3 neighbourhood
        Z = np.full((L[0], L[1]), np.nan)
        for r in out:
            Z[r["idx"]] = r["score"]
        SM = np.full(Z.shape, np.nan)
        for i in range(L[0]):
            for j in range(L[1]):
                if np.isnan(Z[i, j]):
                    continue
                w = Z[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
                if np.sum(~np.isnan(w)) >= 5:
                    SM[i, j] = np.nanmean(w)
        cl = lambda M: [[None if np.isnan(x) else round(float(x), 3) for x in row] for row in M]
        b = np.unravel_index(np.nanargmax(Z), Z.shape)
        pl = None if np.all(np.isnan(SM)) else np.unravel_index(np.nanargmax(SM), SM.shape)
        res["grid"] = dict(xs=[_fmt(q.params[0], v) for v in ranges[0]], ys=[_fmt(q.params[1], v) for v in ranges[1]],
                           z=cl(Z), s=cl(SM), best=[int(b[0]), int(b[1])],
                           plat=None if pl is None else [int(pl[0]), int(pl[1])])
    return res

class TfReq(OptReq):
    tfs: list = []

@app.post("/api/tfscan")
def api_tfscan(q: TfReq):
    """Run the same strategy (and, if parameters are given, the same parameter grid) on several timeframes over ONE common period."""
    base_tf = q.interval if q.interval in TF else "1h"
    tfs = [t for t in dict.fromkeys(str(x).strip().lower() for x in q.tfs) if t in TF]
    if not tfs:
        raise HTTPException(400, "Pick at least one timeframe")
    if q.symbol.strip().upper().startswith("CSV:"):
        raise HTTPException(400, "The timeframe scan needs a market symbol (an imported CSV file has only one timeframe)")
    a, b = _dates(q)
    b_eff = b or int(time.time() * 1000)
    span_req = (b_eff - a) / 60000 if a is not None else q.candles * TF[base_tf]       # wanted period, in minutes
    dropped = []
    while True:                                          # one period that fits every timeframe: <= CAP candles on the finest, >= 100 on the coarsest
        lo, hi = min(tfs, key=TF.get), max(tfs, key=TF.get)
        span = span_req if a is not None else min(span_req, CAP * TF[lo])
        if len(tfs) == 1 or (span / TF[lo] <= CAP and span / TF[hi] >= 100):
            break
        if a is not None:
            far = lo if span / TF[lo] > CAP else hi
        else:
            far = max((lo, hi), key=lambda t: abs(math.log(TF[t] / TF[base_tf])))
        tfs.remove(far)
        dropped.append(far)
    a_eff = a if a is not None else b_eff - int(span * 60000)
    start_s = pd.Timestamp(a_eff, unit="ms", tz="UTC").strftime("%Y-%m-%d")
    rows, dfs = [], {}
    for tf in tfs:
        try:
            dfs[tf] = prep(q.copy(update=dict(interval=tf, start=start_s, end=q.end, candles=CAP)))
            if len(dfs[tf]) < 50:
                del dfs[tf]
                rows.append(dict(tf=tf, error="not enough candles in this period", score=-1e18))
        except HTTPException as e:
            rows.append(dict(tf=tf, error=str(e.detail), score=-1e18))
    if not dfs:
        raise HTTPException(400, "No data for any of the chosen timeframes: " + "; ".join(f"{r['tf']}: {r['error']}" for r in rows))
    ranges = _ranges(q.params) if q.params else []
    if q.params:
        lim = max(1, 6_000_000 // max(1, sum(len(d) for d in dfs.values())))   # combos allowed per timeframe (all timeframes share one time budget)
        total, idxs = _idxs(ranges, q.mode, q.samples, lim, True)
    else:
        total, idxs = 1, [()]
    top = []
    for tf, df in dfs.items():
        out = _run_combos(df, q.copy(update=dict(interval=tf)), q.params, ranges, idxs)
        best = out[0] if out else None
        rows.append(dict(tf=tf, candles=len(df), tested=len(idxs), kept=len(out), score=best["score"] if best else -1e17,
                         best=None if not best else dict(params=best["params"], m=best["m"], score=best["score"])))
        top += [dict(tf=tf, params=r["params"], m=r["m"], score=r["score"]) for r in out[:30]]
    rows.sort(key=lambda r: -r["score"])
    top.sort(key=lambda r: -r["score"])
    t0 = min(int(d["t"].iloc[0]) for d in dfs.values()); t1 = max(int(d["t"].iloc[-1]) for d in dfs.values())
    return dict(rows=rows, top=top[:30], dropped=dropped, t0=t0, t1=t1, total=total, tested=len(idxs))

class WfReq(OptReq):
    windows: int = 5
    is_ratio: float = 3.0
    anchored: bool = False

@app.post("/api/walkforward")
def api_walkforward(q: WfReq):
    """Walk-forward analysis: optimise on an in-sample window, trade the next (unseen) window, slide forward, repeat."""
    df = prep(q)
    n = len(df)
    if not q.params:
        raise HTTPException(400, "Add at least one parameter")
    K, ratio = max(2, min(q.windows, 12)), max(1.0, q.is_ratio)
    m_ = int(n / (ratio + K))
    is_len = int(ratio * m_)
    if m_ < 100 or is_len < 200:
        raise HTTPException(400, f"Not enough candles for {K} windows (each out-of-sample part would only have {m_} candles). Use more candles or fewer windows.")
    ranges = _ranges(q.params)
    lim = max(10, min(300, 3_000_000 // is_len))
    total = math.prod(len(r) for r in ranges)
    mode = "grid" if total <= lim else "random"
    _, idxs = _idxs(ranges, mode, 0, lim, False)
    wins, curve_t, curve_v, scale, rets = [], [], [], 1.0, []
    for w in range(K):
        b = w * m_ + is_len
        a = 0 if q.anchored else w * m_
        dfi = df.iloc[a:b].reset_index(drop=True)
        res = _run_combos(dfi, q, q.params, ranges, idxs)
        row = dict(w=w + 1, is_from=int(df["t"].iloc[a]), is_to=int(df["t"].iloc[b - 1]), oos_from=int(df["t"].iloc[b]), oos_to=int(df["t"].iloc[b + m_ - 1]))
        if not res:
            wins.append(dict(row, params=None, **{"is": None, "oos": None}))
            continue
        best = res[0]
        ro = run_segment(df, _apply(q.strategy, q.params, best["params"]), b, b + m_, q.interval)
        curve_t += ro["t"].tolist()
        curve_v += (scale * ro["eq"]).tolist()
        scale = curve_v[-1]
        rets += [x["ret"] for x in ro["tr"]]
        wins.append(dict(row, params=best["params"], **{"is": best["m"], "oos": ro["m"]}))
    ok = [w for w in wins if w["oos"]]
    if not ok:
        raise HTTPException(400, "No parameter combination passed the filters in any window (try a lower 'min trades').")
    ev = np.array(curve_v) if curve_v else np.array([1.0])
    pos, neg = sum(r for r in rets if r > 0), -sum(r for r in rets if r <= 0)
    is_pc = np.mean([w["is"]["ret"] / is_len for w in ok])
    oos_pc = np.mean([w["oos"]["ret"] / m_ for w in ok])
    step = max(1, len(curve_t) // 1500)
    summary = dict(windows=K, tested=len(ok), profitable=sum(1 for w in ok if w["oos"]["ret"] > 0),
                   oos_return=round((scale - 1) * 100, 2), oos_dd=round(float((ev / np.maximum.accumulate(ev) - 1).min() * 100), 2),
                   oos_trades=len(rets), oos_win=round(sum(1 for r in rets if r > 0) / len(rets) * 100, 1) if rets else 0.0,
                   oos_pf=round(min(pos / neg, 999.0), 2) if neg > 0 else (999.0 if pos > 0 else 0.0),
                   efficiency=round(float(oos_pc / is_pc * 100), 1) if is_pc > 0 else None,
                   is_candles=is_len, oos_candles=m_, combos=len(idxs), sampled=mode == "random", anchored=q.anchored)
    return dict(windows=wins, summary=summary, curve=[dict(time=int(tt), value=round((v - 1) * 100, 3)) for tt, v in zip(curve_t[::step], curve_v[::step])])

class MCReq(Req):
    sims: int = 1000
    method: str = "bootstrap"
    ruin_pct: float = 50.0

@app.post("/api/montecarlo")
def api_mc(q: MCReq):
    df = prep(q)
    try:
        _, trades, cap0 = backtest(df, q.strategy)
    except Exception as e:
        raise HTTPException(400, f"Strategy error: {e!r}")
    if len(trades) < 10:
        raise HTTPException(400, f"Only {len(trades)} trades — Monte Carlo needs at least 10")
    r = np.array([t["ret"] for t in trades])
    n, S = len(r), max(100, min(q.sims, 5000))
    rng = np.random.default_rng(42)
    idx = np.argsort(rng.random((S, n)), axis=1) if q.method == "shuffle" else rng.integers(0, n, (S, n))
    paths = np.concatenate([np.ones((S, 1)), np.cumprod(1 + r[idx], axis=1)], axis=1) * cap0
    dd = (paths / np.maximum.accumulate(paths, axis=1) - 1).min(axis=1) * 100
    fin = (paths[:, -1] / cap0 - 1) * 100
    pc = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    act = cap0 * np.concatenate([[1.0], np.cumprod(1 + r)])
    rd = lambda a: [round(float(x), 2) for x in a]
    adn = float((act / np.maximum.accumulate(act) - 1).min() * 100)
    return dict(n=n, sims=S, method=q.method, ruin_pct=q.ruin_pct, actual=rd(act),
                bands={k: rd(v) for k, v in zip(("p5", "p25", "p50", "p75", "p95"), pc)},
                stats=dict(med_ret=round(float(np.median(fin)), 2), p5_ret=round(float(np.percentile(fin, 5)), 2),
                           p95_ret=round(float(np.percentile(fin, 95)), 2), prob_profit=round(float((fin > 0).mean() * 100), 1),
                           med_dd=round(float(np.median(dd)), 2), worst_dd=round(float(np.percentile(dd, 5)), 2),
                           ruin=round(float((dd <= -q.ruin_pct).mean() * 100), 1),
                           actual_ret=round(float((act[-1] / cap0 - 1) * 100), 2), actual_dd=round(adn, 2)))

# ---------------- chat -> strategy ----------------
DEFAULT_P = {"ema": 20, "sma": 20, "rsi": 14, "atr": 14, "adx": 14, "plus_di": 14, "minus_di": 14, "stoch": 14, "cci": 20,
             "roc": 10, "supertrend": 10, "bb_up": 20, "bb_lo": 20, "hh": 20, "ll": 20, "vol_sma": 20,
             "vwap_slope": 5, "vwap_h_slope": 5, "vwap_l_slope": 5}
ALIAS = [("previous day high", "pd_high"), ("previous day low", "pd_low"), ("previous day close", "pd_close"),
         ("prev day high", "pd_high"), ("prev day low", "pd_low"), ("prev day close", "pd_close"),
         ("yesterday high", "pd_high"), ("yesterday low", "pd_low"), ("yesterday close", "pd_close"),
         ("previous high", "prev_high"), ("previous low", "prev_low"), ("previous close", "prev_close"),
         ("prev high", "prev_high"), ("prev low", "prev_low"), ("prev close", "prev_close"),
         ("upper bollinger", "bb_up"), ("bollinger upper", "bb_up"), ("upper band", "bb_up"),
         ("lower bollinger", "bb_lo"), ("bollinger lower", "bb_lo"), ("lower band", "bb_lo"),
         ("macd signal", "macd_sig"), ("signal line", "macd_sig"), ("moving average", "sma"), ("volume sma", "vol_sma"),
         ("stochastic", "stoch"), ("stoch", "stoch"), ("supertrend", "supertrend"), ("vwap", "vwap"), ("macd", "macd"),
         ("ema", "ema"), ("sma", "sma"), ("rsi", "rsi"), ("atr", "atr"), ("adx", "adx"), ("cci", "cci"), ("roc", "roc"),
         ("price", "close"), ("close", "close"), ("open", "open"), ("high", "high"), ("low", "low"),
         ("volume", "volume"), ("hour", "hour"), ("hh", "hh"), ("ll", "ll")]
DEFAULT_P.update({"vp_poc": 1, "vp_vah": 1, "vp_val": 1, "or_high": 30, "or_low": 30})
ALIAS += [("opening range high", "or_high"), ("opening range low", "or_low"), ("orb high", "or_high"), ("orb low", "or_low"),
          ("or high", "or_high"), ("or low", "or_low"), ("point of control", "vp_poc"), ("poc", "vp_poc"),
          ("value area high", "vp_vah"), ("vah", "vp_vah"), ("value area low", "vp_val"), ("val", "vp_val"),
          ("day open", "day_open"), ("today open", "day_open"), ("day high", "day_high"), ("today high", "day_high"),
          ("day low", "day_low"), ("today low", "day_low"), ("previous week high", "pw_high"), ("previous week low", "pw_low"),
          ("last week high", "pw_high"), ("last week low", "pw_low"), ("pw high", "pw_high"), ("pw low", "pw_low")]
for _n in (1, 2, 3):
    for _a, _k in ((f"vwap upper band {_n}", f"vwap_up{_n}"), (f"vwap lower band {_n}", f"vwap_lo{_n}"),
                   (f"upper vwap band {_n}", f"vwap_up{_n}"), (f"lower vwap band {_n}", f"vwap_lo{_n}"),
                   (f"vwap band {_n} upper", f"vwap_up{_n}"), (f"vwap band {_n} lower", f"vwap_lo{_n}")):
        ALIAS.append((_a, _k))
ALIAS += [("vwap upper band", "vwap_up1"), ("vwap lower band", "vwap_lo1"), ("upper vwap band", "vwap_up1"), ("lower vwap band", "vwap_lo1")]
ALIAS += [("vwap high", "vwap_h"), ("vwap low", "vwap_l"), ("vwap of high", "vwap_h"), ("vwap of low", "vwap_l"), ("vwap of highs", "vwap_h"), ("vwap of lows", "vwap_l")]
ALIAS += [("vwap high slope", "vwap_h_slope"), ("vwap low slope", "vwap_l_slope"), ("slope of vwap high", "vwap_h_slope"), ("slope of vwap low", "vwap_l_slope"),
          ("vwap slope", "vwap_slope"), ("slope of vwap", "vwap_slope")]
ALIASD = dict(ALIAS)
PHR = {"bullish engulfing": "bull_engulf", "bearish engulfing": "bear_engulf", "hammer": "hammer",
       "shooting star": "shooting_star", "doji": "doji", "inside bar": "inside_bar", "bullish candle": "bull_candle",
       "green candle": "bull_candle", "bearish candle": "bear_candle", "red candle": "bear_candle"}
_ALT = "|".join(re.escape(a) for a, _ in sorted(ALIAS, key=lambda x: -len(x[0])))
_OPD = r"(?:(?<![a-z_])(?:%s)(?![a-z_])|-?\d+(?:\.\d+)?)" % _ALT
_OPR = (r"(?:(?:cross(?:es|ed|ing)?|break(?:s|ing)?)\s+(?:above|over|up(?:\s+through)?|upwards?|out above)"
        r"|(?:cross(?:es|ed|ing)?|break(?:s|ing)?)\s+(?:below|under|down(?:\s+through)?|downwards?)"
        r"|(?:is\s+|goes\s+|closes\s+|close\s+|stays\s+)?(?:above|greater than|more than|higher than|over|>)"
        r"|(?:is\s+|goes\s+|closes\s+|close\s+|stays\s+)?(?:below|less than|lower than|under|<))")
_CL = re.compile(r"(?P<a>%s)(?:\s*\(?\s*(?P<ap>\d+)\s*\)?)?\s+(?P<op>%s)\s+(?P<b>%s)(?:\s*\(?\s*(?P<bp>\d+)\s*\)?)?" % (_OPD, _OPR, _OPD))
_EL = re.compile(r"(?:\band\b|\bor\b|,)\s*(?P<op>%s)\s+(?P<b>%s)(?:\s*\(?\s*(?P<bp>\d+)\s*\)?)?" % (_OPR, _OPD))
_ALT0 = "|".join(re.escape(a) for a, k in sorted(ALIAS, key=lambda x: -len(x[0])) if KIND_FLAG[k] in (0, 3) and k not in ("close", "open", "high", "low", "volume", "hour"))
_RT = re.compile(r"retest(?:s|ed)?(?:\s+of)?(?:\s+the)?\s+(?P<lv>%s)" % _ALT0)
_SLV = re.compile(r"(?:sl|stop ?loss)\s+(?:at|on|below|above)\s+(?:the\s+)?(?P<lv>%s)" % _ALT0)
_MARK = re.compile(r"\b(exit|square off|close (?:the )?(?:long|short|position|trade)|entry|enter|buy|sell|short|long|arm(?:ed|s|ing)?)\b")
OPTXT = {">": "is above", "<": "is below", "x_up": "crosses above", "x_dn": "crosses below"}
HELP = ("Mujhe koi rule samajh nahi aaya. Is tarah likho:\n"
        "“long entry when ema 9 crosses above ema 21 and rsi 14 below 70; exit when rsi above 80; sl 1% tp 2%”\n"
        "“short when close crosses below supertrend; 15m ethusdt”\n"
        "“buy on bullish engulfing, trade only between 8 and 20 utc”\n"
        "“close above opening range high; 15 min opening range from 13:30 utc” (5m timeframe ke saath)\n"
        "“long when close crosses above poc and above previous day high” (volume profile: poc, vah, val)\n"
        "“long when green candle and close below vwap, enter on break of signal candle, sl at signal candle, rr 1:1, stop trading for the day after first target” (candle-based SL/RR)\n"
        "“new strategy” likhne se sab reset hota hai, “add …” likhne se rule jud jata hai.")

def ensure(st):
    out = {g: {"logic": "AND", "rules": []} for g in GROUPS}
    out.update({"direction": "long", "sl_pct": 1, "tp_pct": 2, "fee_pct": 0.05, "capital": 10000, "size_pct": 100, "leverage": 1})
    for k, v in (st or {}).items():
        if k in GROUPS:
            if isinstance(v, dict):
                out[k] = {"logic": "OR" if v.get("logic") == "OR" else "AND", "rules": list(v.get("rules") or [])}
        else:
            out[k] = v
    return out

def _co(o):
    k = o["k"]
    if k not in KIND_FLAG:
        raise ValueError(f"unknown indicator {k}")
    if k == "num":
        return {"k": "num", "v": float(o["v"])}
    if KIND_FLAG[k] == 3:
        return {"k": k, "p": max(1, min(int(o.get("p") or 30), 1440)), "q": max(0.0, min(float(o.get("q") or 0), 23.99))}
    return {"k": k, "p": max(1, min(int(o.get("p") or DEFAULT_P.get(k, 14)), 500))} if KIND_FLAG[k] == 1 else {"k": k}

def clean_strategy(st, cur):
    out, st = ensure(cur), st or {}
    for g in GROUPS:
        gg = st.get(g)
        if isinstance(gg, dict):
            rules = []
            for r in gg.get("rules") or []:
                if r["op"] not in OPTXT:
                    raise ValueError(f"bad operator {r['op']}")
                rules.append({"l": _co(r["l"]), "op": r["op"], "r": _co(r["r"])})
            out[g] = {"logic": "OR" if gg.get("logic") == "OR" else "AND", "rules": rules}
    if st.get("direction") in ("long", "short", "both"):
        out["direction"] = st["direction"]
    if st.get("sl_mode") in ("pct", "candle", "atr"): out["sl_mode"] = st["sl_mode"]
    if st.get("vwap_anchor") in ("week", "month"): out["vwap_anchor"] = st["vwap_anchor"]
    if st.get("entry_mode") in ("next_open", "break"): out["entry_mode"] = st["entry_mode"]
    if "rr" in st: out["rr"] = max(0.1, min(float(st["rr"]), 20.0))
    if "stop_after_tp" in st: out["stop_after_tp"] = bool(st["stop_after_tp"])
    for k in ("hedge", "no_weekend", "arm_cancel"):
        if k in st: out[k] = bool(st[k])
    for k in ("entry_level_long", "sl_level_long", "entry_level_short", "sl_level_short"):
        if st.get(k): out[k] = _co(st[k])
    for k, hi in (("slip_pct", 5), ("be_r", 50), ("be_off", 50), ("trail_r", 50), ("trail_atr", 50), ("sl_atr", 50), ("atr_p", 500), ("max_sl_pct", 100), ("min_sl_pct", 100), ("trail_act_r", 50), ("max_bars", 100000), ("cooldown", 10000),
                  ("ptp_r", 50), ("ptp_pct", 100), ("risk_pct", 100), ("risk_amt", 1e9), ("max_daily_loss_pct", 100), ("daily_profit_pct", 1000), ("max_consec_losses_day", 100),
                  ("hours_from", 24), ("hours_to", 24)):
        if k in st:
            out[k] = max(0.0, min(float(st[k]), hi))
    if "days_allowed" in st:
        out["days_allowed"] = "".join(sorted({c for c in str(st["days_allowed"]) if c in "0123456"}))
    if "max_sl_day" in st: out["max_sl_day"] = max(0, min(int(st["max_sl_day"]), 1000))
    if "max_trades_day" in st: out["max_trades_day"] = max(0, min(int(st["max_trades_day"]), 100))
    for k, hi in (("sl_pct", 100), ("tp_pct", 1000), ("fee_pct", 5), ("size_pct", 100), ("leverage", 100), ("capital", 1e9)):
        if k in st:
            out[k] = max(0.0, min(float(st[k]), hi))
    return out

VLAB0 = {"vwap_h": "VWAP (of highs)", "vwap_l": "VWAP (of lows)"}
VLAB = {f"vwap_{d}{n}": f"VWAP {'upper' if d == 'up' else 'lower'} band {n}" for d in ("up", "lo") for n in (1, 2, 3)}

VLAB.update(VLAB0)

def _dsc(o):
    if o["k"] in VLAB:
        return VLAB[o["k"]]
    return f"{o['v']:g}" if o["k"] == "num" else o["k"].upper() + (f" {o['p']}" if "p" in o else "") + (f" @{o['q']:g}h UTC" if "q" in o else "")

PNAME = {"bull_candle": "Green candle", "bear_candle": "Red candle", "bull_engulf": "Bullish engulfing", "bear_engulf": "Bearish engulfing",
         "hammer": "Hammer", "shooting_star": "Shooting star", "doji": "Doji", "inside_bar": "Inside bar"}

def _rtxt(r):
    if r["l"]["k"] in PNAME and r["op"] == ">" and r["r"]["k"] == "num" and r["r"]["v"] == 0.5:
        return f"{PNAME[r['l']['k']]} formed"
    return f"{_dsc(r['l'])} {OPTXT[r['op']]} {_dsc(r['r'])}"

def _dg(g):
    return (" OR " if g["logic"] == "OR" else " AND ").join(_rtxt(r) for r in g["rules"])

def _opd(tok, per, ctx):
    tok = tok.strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", tok):
        return {"k": "num", "v": float(tok)}
    k = ALIASD[tok]
    if KIND_FLAG[k] == 3:
        return {"k": k, "p": ctx["or"][0], "q": ctx["or"][1]}
    if k.startswith("vp_"):
        return {"k": k, "p": ctx["vp"]}
    return {"k": k, "p": int(per) if per else DEFAULT_P.get(k, 14)} if KIND_FLAG[k] == 1 else {"k": k}

def _op(s):
    if re.search(r"cross|break", s):
        return "x_dn" if re.search(r"below|under|down", s) else "x_up"
    return "<" if re.search(r"below|less|lower|under|<", s) else ">"

def _prep(t):
    t = t.replace("'s ", " ").replace("’s ", " ")
    t = re.sub(r"(\d+)[- ]?(?:bar|candle|period|day)s?\s+high(?:est)?", r"hh \1", t)
    t = re.sub(r"(\d+)[- ]?(?:bar|candle|period|day)s?\s+low(?:est)?", r"ll \1", t)
    t = re.sub(r"highest high(?: of| over)?\s+(\d+)", r"hh \1", t)
    t = re.sub(r"lowest low(?: of| over)?\s+(\d+)", r"ll \1", t)
    t = re.sub(r"\b(ema|sma|rsi|atr|adx|cci|roc|stoch|supertrend)(\d+)", r"\1 \2", t)
    t = re.sub(r"\b(\d+)[- ]?(ema|sma|rsi)\b", r"\2 \1", t)
    return t.replace("%", " ").replace("≥", ">").replace("≤", "<")

def basic_parse(msg, cur):
    t = _prep(msg.lower())
    st, changed, notes = ensure(cur), False, []
    if re.search(r"\b(new strategy|reset|start over|from scratch|clear all)\b", t):
        for g in GROUPS:
            st[g] = {"logic": "AND", "rules": []}
        for k in ("sl_mode", "entry_mode", "rr", "stop_after_tp", "max_trades_day", "hedge", "no_weekend", "arm_cancel", "max_sl_day", "entry_level_long", "entry_level_short", "sl_level_long", "sl_level_short",
                  "slip_pct", "be_r", "trail_r", "trail_atr", "sl_atr", "atr_p", "max_sl_pct", "min_sl_pct", "vwap_anchor", "max_bars", "cooldown", "ptp_r", "ptp_pct", "risk_pct", "risk_amt", "max_daily_loss_pct", "daily_profit_pct", "max_consec_losses_day", "exit_time", "tz"):
            st.pop(k, None)
        changed = True
    ctx = {"or": (30, 0.0), "vp": 1}
    TZW = {"ct": "America/Chicago", "cst": "America/Chicago", "cdt": "America/Chicago", "central": "America/Chicago", "chicago": "America/Chicago",
           "et": "America/New_York", "est": "America/New_York", "edt": "America/New_York", "eastern": "America/New_York", "new york": "America/New_York"}
    if re.search(r"opening range|\borb\b", t):
        md = re.search(r"(\d+)\s*(?:min(?:ute)?s?)\b", t)
        ms = re.search(r"(?:from|at|starting|start)\s+(\d{1,2})(?::(\d\d))?\s*(utc|gmt|ist|ct|cst|cdt|central|chicago|et|est|edt|eastern|new york)?\b", t)
        hr, zn = 0.0, None
        if ms:
            zn = ms.group(3)
            hr = int(ms.group(1)) + int(ms.group(2) or 0) / 60
            if zn == "ist":
                hr -= 5.5
            elif zn in TZW:                  # exchange time zone: keep the local clock time, DST is handled by the engine
                st["tz"] = TZW[zn]; changed = True
        ctx["or"] = (int(md.group(1)) if md else 30, round(hr % 24, 2))
        notes.append(f"Opening range: {ctx['or'][0]} min from {int(ctx['or'][1])}:{round(ctx['or'][1] % 1 * 60):02d} {st['tz'] + ' time' if zn in TZW else 'UTC'} (use timeframe ≤ range length)")
    mv = re.search(r"\b(weekly|week|monthly|month)\s+(?:anchored\s+)?vwap|\bvwap\s+(?:is\s+)?(weekly|monthly)\b|\banchored\s+(weekly|monthly)\s+vwap", t)
    if mv:
        st["vwap_anchor"] = "month" if (next(g for g in mv.groups() if g)).startswith("month") else "week"
        notes.append(f"VWAP restarts every {st['vwap_anchor']} (instead of every day)"); changed = True
    elif re.search(r"\b(daily|session|day)\s+vwap", t):
        st.pop("vwap_anchor", None)
    t = re.sub(r"\bvwap\s+(?:weekly|monthly)\b", "vwap", re.sub(r"(?:\b(?:weekly|monthly|week|month|session|daily|day|anchored)\s+)+(?=vwap)", "", t))   # the adjective only picks the restart period
    mx = re.search(r"(?:exit|close|square off)(?:\s+(?:all|the))?(?:\s+(?:trades?|positions?))?\s+(?:at|by|before)\s+(\d{1,2}):(\d\d)\s*(utc|ist|ct|cst|cdt|central|chicago|et|est|edt|eastern|new york)?\b", t)
    if mx:
        zx = mx.group(3)
        st["exit_time"] = f"{int(mx.group(1)):02d}:{mx.group(2)}"
        if zx in TZW:
            st["tz"] = TZW[zx]
        elif zx == "ist":
            st["tz"] = "Asia/Kolkata"
        elif zx == "utc" or not st.get("tz"):
            st["tz"] = "UTC"
        notes.append(f"Time exit at {st['exit_time']} ({st['tz']}); no new entries from then on"); changed = True
    mv = re.search(r"(?:last|past|previous|prev)\s+(\d+)\s+days?", t)
    if mv:
        ctx["vp"] = max(1, min(int(mv.group(1)), 30))
    ev, spans = [], []
    for m in _CL.finditer(t):
        ev.append((m.start(), "c", m)); spans.append((m.start(), m.end()))
    for ph, key in PHR.items():
        for m in re.finditer(re.escape(ph), t):
            ev.append((m.start(), "p", key)); spans.append((m.start(), m.end()))
    lv = {}
    for m in _RT.finditer(t):
        ev.append((m.start(), "r", ALIASD[m.group("lv")])); spans.append((m.start(), m.end()))
    for m in _SLV.finditer(t):
        ev.append((m.start(), "s", ALIASD[m.group("lv")])); spans.append((m.start(), m.end()))
    for m in _EL.finditer(t):  # "... and below X": reuse the previous left operand
        if not any(a <= m.start() < b or m.start() <= a < m.end() for a, b in spans):
            ev.append((m.start(), "e", m)); spans.append((m.start(), m.end()))
    for m in _MARK.finditer(t):
        if not any(a <= m.start() < b for a, b in spans):
            ev.append((m.start(), "m", m.group(1)))
    for m in re.finditer(r"[.;\n](?!\d)", t):
        ev.append((m.start(), "b", None))
    ev.sort(key=lambda e: e[0])
    new, side, mode_, last = {g: [] for g in GROUPS}, "long", "entry", None
    for pos, kd, v in ev:
        if kd == "m":
            sd = "short" if v in ("short", "sell") or v.endswith("short") else "long" if v in ("long", "buy") or v.endswith("long") else None
            if t[max(0, pos - 4):pos] == "for " and last and sd:  # "... for short" -> move previous rule
                g0, r0 = last
                new[g0].remove(r0)
                last = (f"{g0.split('_')[0]}_{sd}", r0)
                new[last[0]].append(r0)
            elif v.startswith(("exit", "square", "close")):
                mode_, side = "exit", sd or side
            elif v.startswith("arm"):
                mode_ = "arm"
            elif v in ("entry", "enter"):
                mode_ = "entry"
            else:
                side = sd or side
                mode_ = "entry" if v in ("buy", "sell") else mode_
        elif kd == "b":
            mode_ = "entry"
        elif kd in ("r", "s"):
            lv[("entry" if kd == "r" else "sl") + "_level_" + side] = ({"k": v, "p": ctx["or"][0], "q": ctx["or"][1]} if KIND_FLAG[v] == 3 else {"k": v})
        elif kd == "e":
            if last:
                r0 = {"l": dict(last[1]["l"]), "op": _op(v["op"]), "r": _opd(v["b"], v["bp"], ctx)}
                new[last[0]].append(r0)
                last = (last[0], r0)
        else:
            g = f"{mode_}_{side}"
            r0 = ({"l": _opd(v["a"], v["ap"], ctx), "op": _op(v["op"]), "r": _opd(v["b"], v["bp"], ctx)} if kd == "c"
                  else {"l": {"k": v}, "op": ">", "r": {"k": "num", "v": 0.5}})
            new[g].append(r0)
            last = (g, r0)
    use_or = bool(re.search(r"\bor\b", t)) and not re.search(r"\band\b", t)
    add = bool(re.search(r"\b(add|also|plus|additionally)\b", t))
    for key, op in lv.items():
        st[key] = op; changed = True
    for sd_ in ("long", "short"):
        if f"entry_level_{sd_}" in lv or f"sl_level_{sd_}" in lv:
            notes.append(f"{sd_.title()}: enter on retest of {_dsc(st[f'entry_level_{sd_}'])}, stop-loss at {_dsc(st.get(f'sl_level_{sd_}') or {'k': 'close'})}" if st.get(f"entry_level_{sd_}") else f"{sd_.title()}: stop-loss at {_dsc(st[f'sl_level_{sd_}'])}, take-profit = rr x risk")
    label = {"arm_long": "Long arm (setup)", "arm_short": "Short arm (setup)", "entry_long": "Long entry", "exit_long": "Long exit", "entry_short": "Short entry", "exit_short": "Short exit"}
    for g in GROUPS:
        if new[g]:
            st[g] = {"logic": "OR" if use_or else "AND", "rules": (st[g]["rules"] if add else []) + new[g]}
            notes.append(f"{label[g]}: {_dg(st[g])}"); changed = True
    tm = re.search(r"(?:between|from)\s+(\d{1,2})(?::\d\d)?\s*(?:and|to|-)\s*(\d{1,2})(?::\d\d)?\s*(?:utc|gmt|hours?|hrs?|session)", t)
    if tm:
        a, b = int(tm.group(1)), int(tm.group(2))
        for g in ("entry_long", "entry_short"):
            if st[g]["rules"] and st[g]["logic"] == "AND" and not any(r["l"]["k"] == "hour" for r in st[g]["rules"]):
                st[g]["rules"] += [{"l": {"k": "hour"}, "op": ">", "r": {"k": "num", "v": a - 0.5}},
                                   {"l": {"k": "hour"}, "op": "<", "r": {"k": "num", "v": b - 0.5}}]
        notes.append(f"Trade only {a}:00–{b}:00 UTC"); changed = True
    d = None
    if re.search(r"(long only|only long|buy only|only buy)", t): d = "long"
    elif re.search(r"(short only|only short|sell only|only sell)", t): d = "short"
    elif re.search(r"\b(both|long and short|long/short|long \+ short|both sides)\b", t): d = "both"
    elif new["entry_long"] or new["entry_short"] or new["arm_long"] or new["arm_short"]:
        hl, hs = bool(st["entry_long"]["rules"] or st["arm_long"]["rules"]), bool(st["entry_short"]["rules"] or st["arm_short"]["rules"])
        d = "both" if hl and hs else "short" if hs else "long"
    if d and d != st["direction"]:
        st["direction"] = d; notes.append(f"Direction: {d}"); changed = True
    spec = (("sl_mode", "candle", r"(?:sl|stop ?loss)\s+(?:at|below|above|on)\s+(?:the\s+)?(?:signal|setup|entry|trigger)\s+candle", "Stop-loss: signal candle low (long) / high (short)"),
            ("entry_mode", "break", r"(?:enter|entry)?\s*(?:on\s+)?break(?:out)?\s+of\s+(?:the\s+)?(?:signal|setup)\s+candle", "Entry: when the next candle breaks the signal candle high (long) / low (short)"),
            ("hedge", True, r"\bhedge(?:\s+mode)?\b|allow\s+long\s+and\s+short\s+(?:together|at\s+the\s+same\s+time)", "Hedge: long and short can be open together"),
            ("arm_cancel", True, r"cancel\w*\s+(?:the\s+)?setups?\s+(?:when|on|if)\s+opposite(?:\s+side)?", "A pending setup is cancelled when the opposite side becomes valid"),
            ("no_weekend", True, r"no\s+(?:new\s+)?(?:entries|trades|trading)\s+on\s+weekends?|no\s+weekend(?:\s+(?:trades|trading|entries))?|skip\s+weekends?", "No new entries on Saturday / Sunday"),
            ("stop_after_tp", True, r"stop\w*\s+(?:trading\s+)?(?:for\s+the\s+day\s+)?after\s+(?:the\s+)?(?:first\s+|1\s+|one\s+)?(?:tp|target)", "Stop trading for the day after a take-profit"))
    for key, val, pat, note in spec:
        if re.search(pat, t):
            st[key] = val; notes.append(note); changed = True
            t = re.sub(pat, " ", t)
    extra = ((r"slippage\D{0,10}?(\d+(?:\.\d+)?)", "slip_pct", float, "Slippage"),
             (r"(?:break[- ]?even|\bbe\b)\D{0,25}?(\d+(?:\.\d+)?)\s*r\b", "be_r", float, "Break-even after (R)"),
             (r"trail\w*(?:\s+stop)?\D{0,15}?(\d+(?:\.\d+)?)\s*atr", "trail_atr", float, "Trailing stop (ATR x)"),
             (r"trail\w*(?:\s+stop)?\D{0,15}?(\d+(?:\.\d+)?)\s*r\b", "trail_r", float, "Trailing stop (R)"),
             (r"(?:exit|close)\s+after\s+(\d+)\s+(?:bars|candles)|time\s*stop\D{0,6}(\d+)\s*(?:bars|candles)", "max_bars", int, "Time stop (bars)"),
             (r"cool[- ]?down\D{0,10}?(\d+)", "cooldown", int, "Cool-down (bars)"),
             (r"risk\s+(\d+(?:\.\d+)?)\s*(?:per|of)\s*(?:trade|equity|account)", "risk_pct", float, "Risk per trade (% of equity)"),
             (r"max(?:imum)?\s+daily\s+loss\D{0,6}(\d+(?:\.\d+)?)", "max_daily_loss_pct", float, "Max daily loss %"),
             (r"daily\s+profit(?:\s+target)?\D{0,6}(\d+(?:\.\d+)?)", "daily_profit_pct", float, "Daily profit target %"),
             (r"(?:stop|pause)\D{0,25}?after\s+(\d+)\s+(?:consecutive\s+)?(?:losses|losing)", "max_consec_losses_day", int, "Pause after consecutive losses (per day)"))
    for pat, key, typ, nm in extra:
        mx = re.search(pat, t)
        if mx:
            v = next(g for g in mx.groups() if g)
            st[key] = typ(v); notes.append(f"{nm}: {st[key]:g}"); changed = True
            t = t.replace(mx.group(0), " ")
    mp = re.search(r"partial\D{0,10}?(\d+(?:\.\d+)?)\s*(?:at|@)\s*(\d+(?:\.\d+)?)\s*r\b", t)
    if mp:
        st["ptp_pct"], st["ptp_r"] = float(mp.group(1)), float(mp.group(2)); notes.append(f"Partial take-profit: {mp.group(1)}% at {mp.group(2)}R (stop moves to entry)"); changed = True
        t = t.replace(mp.group(0), " ")
    ms_ = re.search(r"max(?:imum)?\s+(\d+)\s+(?:stop[- ]?loss(?:es)?|sls?)\s+(?:hits\s+)?(?:per|a|each)\s+day", t)
    if ms_:
        st["max_sl_day"] = int(ms_.group(1)); notes.append(f"Max stop-losses per day: {ms_.group(1)} (then no new entries)"); changed = True
        t = t.replace(ms_.group(0), " ")
    mt = re.search(r"max(?:imum)?\s+(\d+)\s+trades?\s+(?:per|a|each)\s+day", t)
    if mt:
        st["max_trades_day"] = int(mt.group(1)); notes.append(f"Max trades per day: {mt.group(1)}"); changed = True
        t = t.replace(mt.group(0), " ")
    num = lambda p: (lambda m: float(m.group(1)) if m else None)(re.search(p, t))
    for key, pat in (("max_sl_pct", r"(?:skip|ignore|avoid|no|don'?t take)\s+(?:the\s+)?trades?\s+(?:if|when|with|having)\s+(?:the\s+)?(?:sl|stop ?loss|stop)\s+(?:is\s+)?(?:above|over|more than|bigger than|wider than|greater than|>)\s*(\d+(?:\.\d+)?)|max(?:imum)?\s+(?:sl|stop ?loss|stop)\s+(?:size|distance|width)\D{0,4}(\d+(?:\.\d+)?)"),
                     ("min_sl_pct", r"(?:skip|ignore|avoid|no|don'?t take)\s+(?:the\s+)?trades?\s+(?:if|when|with|having)\s+(?:the\s+)?(?:sl|stop ?loss|stop)\s+(?:is\s+)?(?:below|under|less than|smaller than|tighter than|<)\s*(\d+(?:\.\d+)?)|min(?:imum)?\s+(?:sl|stop ?loss|stop)\s+(?:size|distance|width)\D{0,4}(\d+(?:\.\d+)?)")):
        mf = re.search(pat, t)
        if mf:
            st[key] = float(next(g for g in mf.groups() if g))
            t = t.replace(mf.group(0), " ")
            notes.append(f"Skip trades whose stop is {'wider' if key.startswith('max') else 'tighter'} than {st[key]:g}% of the entry price"); changed = True
    ma = re.search(r"(?:\bsl\b|stop ?loss)\s*(?:of|at|is|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:x\s*)?atr\b|\batr\s+(?:sl|stop(?:\s*loss)?)\D{0,6}?(\d+(?:\.\d+)?)|(?:\bsl\b|stop ?loss)\s+(?:of\s+|at\s+|is\s+)?atr\D{0,8}?(\d+(?:\.\d+)?)", t)
    if ma:
        st["sl_mode"], st["sl_atr"] = "atr", float(next(g for g in ma.groups() if g))
        t = t.replace(ma.group(0), " ")
        mp = re.search(r"atr\s*(?:period|length)\D{0,3}(\d+)|(\d+)\s*(?:period\s*)?atr\s*period", t)
        if mp: st["atr_p"] = int(mp.group(1) or mp.group(2))
        notes.append(f"Stop-loss: {st['sl_atr']:g} x ATR({int(st.get('atr_p') or 14)}) from the entry price, take-profit = rr x risk"); changed = True
    for key, off, pat, nm in (("sl_pct", r"(?:no|without|remove|disable)\s+(?:the\s+)?(?:sl|stop ?loss)", r"(?:\bsl\b|stop ?loss)\D{0,15}?(\d+(?:\.\d+)?)", "SL"),
                              ("tp_pct", r"(?:no|without|remove|disable)\s+(?:the\s+)?(?:tp|take ?profit|target)", r"(?:\btp\b|take ?profit|target)\D{0,15}?(\d+(?:\.\d+)?)", "TP")):
        if re.search(off, t): st[key] = 0; notes.append(f"{nm}: off"); changed = True
        elif num(pat) is not None: st[key] = num(pat); notes.append(f"{nm}: {st[key]:g}%"); changed = True
    rr = re.search(r"\b(?:rr|risk[ -]?reward)\D{0,6}(\d+(?:\.\d+)?)(?:\s*[:/]\s*(\d+(?:\.\d+)?))?", t)
    if rr and (st.get("sl_mode") in ("candle", "atr") or any(k in st for k in ("sl_level_long", "sl_level_short"))):
        st["rr"] = float(rr.group(2)) / float(rr.group(1)) if rr.group(2) else float(rr.group(1))
        notes.append(f"Risk-reward: 1:{st['rr']:g}"); changed = True
    elif rr and st["sl_pct"]:
        st["tp_pct"] = round(st["sl_pct"] * (float(rr.group(2)) / float(rr.group(1)) if rr.group(2) else float(rr.group(1))), 3)
        notes.append(f"TP: {st['tp_pct']:g}% (risk-reward)"); changed = True
    for key, pat, nm in (("fee_pct", r"(?:fees?|commission)\D{0,15}?(\d+(?:\.\d+)?)", "Fee"), ("capital", r"(?:capital|balance)\D{0,15}?(\d+(?:\.\d+)?)", "Capital"),
                         ("size_pct", r"(?:position size|size)\D{0,15}?(\d+(?:\.\d+)?)", "Size")):
        if num(pat) is not None: st[key] = num(pat); notes.append(f"{nm}: {st[key]:g}"); changed = True
    lv = re.search(r"leverage\D{0,10}?(\d+)|\b(\d+)\s*x\b", t)
    if lv: st["leverage"] = float(lv.group(1) or lv.group(2)); notes.append(f"Leverage: {st['leverage']:g}x"); changed = True
    sym = iv = None
    ms = re.search(r"\b([a-z0-9]{2,10}(?:usdt|usdc|btc))\b", t)
    coins = {"btc": "BTCUSDT", "bitcoin": "BTCUSDT", "eth": "ETHUSDT", "ethereum": "ETHUSDT", "sol": "SOLUSDT", "solana": "SOLUSDT",
             "bnb": "BNBUSDT", "xrp": "XRPUSDT", "doge": "DOGEUSDT",
             "nq": "NQ", "nasdaq": "NQ", "snp": "ES", "sp500": "ES", "spx": "ES", "s&p": "ES", "gold": "GOLD", "xau": "GOLD", "xauusd": "GOLD"}
    mc = re.search(r"\b(btc|bitcoin|eth|ethereum|sol|solana|bnb|xrp|doge|nq|nasdaq|snp|sp500|spx|s&p|gold|xau|xauusd)\b", t)
    sym = ms.group(1).upper() if ms else coins[mc.group(1)] if mc else None
    mi = re.search(r"\b(1m|3m|5m|15m|30m|1h|2h|4h|1d)\b", t)
    iv = mi.group(1) if mi else "1d" if "daily" in t else "1h" if "hourly" in t else None
    if sym: notes.append(f"Symbol: {sym}"); changed = True
    if iv: notes.append(f"Timeframe: {iv}"); changed = True
    reply = ("Done ✅\n" + "\n".join(notes) + "\nRules left side mein dekh lo, backtest chal raha hai.") if changed else HELP
    return dict(reply=reply, strategy=st, symbol=sym, interval=iv, changed=changed, mode="basic")

_AI_CALLS = []

def _ai_ok():
    now = time.time()
    _AI_CALLS[:] = [x for x in _AI_CALLS if now - x < 3600]
    if len(_AI_CALLS) >= 40:
        return False
    _AI_CALLS.append(now)
    return True

def _ai_sys():
    cat = "; ".join(f"{g}: " + ", ".join(k + ("(p)" if v == 1 else "(p,q)" if v == 3 else "") for k, v in d.items()) for g, d in CATALOG.items())
    return ("You convert a trader's plain-language request into a strategy JSON for a backtesting app. Return ONLY one JSON object, no markdown: "
            '{"reply": short friendly explanation in the user\'s language (Hinglish is fine), "symbol": Binance pair like BTCUSDT or null, '
            '"interval": one of 1m,3m,5m,15m,30m,1h,2h,4h,1d or null, "strategy": the FULL updated strategy}. '
            'Strategy keys: direction (long|short|both); entry_long, exit_long, entry_short, exit_short, each {"logic":"AND"|"OR","rules":[{"l":operand,"op":op,"r":operand}]}; '
            'sl_pct and tp_pct (percent, 0=off); fee_pct; size_pct; leverage; capital; optional vwap_anchor ("week" or "month": the VWAP operands restart every week (Monday) / month instead of every day; armed setups then also survive across days inside that period); optional max_sl_pct / min_sl_pct (skip a trade whose stop distance is wider / tighter than that percent of the entry price; 0 = off); optional sl_mode (pct, atr or candle; with "atr" the stop is sl_atr x ATR(atr_p, default 14) from the entry price and take-profit = rr x risk; candle: stop at the signal candle low for longs and high for shorts), rr (take-profit = rr x risk when sl_mode is candle), entry_mode (next_open or break: enter when the candle after the signal candle breaks its high for longs and low for shorts), stop_after_tp (true: no more trades that UTC day after a take-profit), max_trades_day (0=off), hedge, arm_cancel (true: when the arm rules of one side become true, the pending setup of the other side is cancelled), no_weekend, max_sl_day, slip_pct (slippage %), be_r (move stop to break-even after this many R), trail_r / trail_atr (trailing stop in R or in ATR multiples), max_bars (time stop), cooldown (bars to wait after a trade), ptp_r + ptp_pct (partial take-profit at R, % of position), risk_pct (risk % of equity per trade), hours_from + hours_to (UTC entry window), days_allowed (string of weekday digits, 0=Monday), max_daily_loss_pct, daily_profit_pct, max_consec_losses_day, and entry_level_long / sl_level_long / entry_level_short / sl_level_short (operands: after the arm rules were true that day, enter when price retests the entry level; stop at the sl level; take-profit = rr x risk). sl_level_long / sl_level_short also work WITHOUT an entry level: the entry rules then trigger the trade (entry at the next open) with the stop at that level and take-profit = rr x risk (for example an opening-range breakout with the stop at or_low). tz (IANA name such as "America/Chicago" or "America/New_York") makes opening-range operands use LOCAL clock time with daylight saving, and exit_time ("HH:MM" in that tz) closes any open position at that time and blocks new entries from then on. Operand: {"k":kind,"p":period} (p only for kinds marked (p)) or {"k":"num","v":number}. '
            'op is one of ">", "<", "x_up" (crosses above), "x_dn" (crosses below). Available kinds - ' + cat + ". "
            'Candle patterns (bull_candle, bear_candle, bull_engulf, bear_engulf, hammer, shooting_star, doji, inside_bar) are 1/0 series: use {"l":{"k":"hammer"},"op":">","r":{"k":"num","v":0.5}}. '
            "hour is the UTC hour 0-23 (hours 8 to 19 means hour > 7.5 AND hour < 19.5); dow 0=Monday. pd_* are previous UTC day values, prev_* the previous candle; "
            "hh/ll are the highest high / lowest low of the previous p candles (breakout: close > hh). supertrend is bullish when close > supertrend. "
            "or_high/or_low = opening range high/low: p = range length in minutes, q = start hour in UTC (decimal, e.g. 13.5 = 13:30; 9:15 IST = 3.75); valid only after the range completes each UTC day; the timeframe should not be larger than p. "
            "vp_poc/vp_vah/vp_val = point of control / value-area high / value-area low (70%) of the volume profile built from the previous p days. day_open/day_high/day_low are today's values so far; pw_* previous week. vwap_up1..3 / vwap_lo1..3 = daily VWAP plus or minus 1, 2, 3 volume-weighted standard deviations. "
            "Entries fill at the next candle open. When the user asks to change or add something, keep the rest of the current strategy; if they ask for a new strategy, replace everything. "
            "Exits are optional (SL/TP can be the only exit). If something cannot be expressed with these kinds, use the closest and say so in reply.")

def ai_chat(msg, cur, sym, tf, key):
    r = requests.post("https://api.anthropic.com/v1/messages", timeout=45,
                      headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                      json={"model": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"), "max_tokens": 1500, "system": _ai_sys(),
                            "messages": [{"role": "user", "content": f"Current strategy JSON:\n{json.dumps(cur)}\nCurrent market: {sym} {tf}\n\nUser request: {msg}"}]})
    r.raise_for_status()
    txt = "".join(b.get("text", "") for b in r.json()["content"])
    j = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
    s = str(j.get("symbol") or "").upper()
    return dict(reply=str(j.get("reply", ""))[:700], strategy=clean_strategy(j["strategy"], cur),
                symbol=s if re.fullmatch(r"[A-Z0-9]{5,20}", s) else None,
                interval=j.get("interval") if j.get("interval") in TF else None, changed=True, mode="ai")

class ChatReq(BaseModel):
    message: str
    strategy: dict = {}
    symbol: str = ""
    interval: str = ""

@app.post("/api/chat")
def api_chat(q: ChatReq):
    msg = q.message.strip()[:1000]
    if not msg:
        raise HTTPException(400, "Empty message")
    cur, key, note = ensure(q.strategy), os.environ.get("ANTHROPIC_API_KEY"), ""
    if key:
        if _ai_ok():
            try:
                return ai_chat(msg, cur, q.symbol, q.interval, key)
            except Exception as e:
                note = f"(AI error: {str(e)[:80]} — basic parser use hua)\n"
        else:
            note = "(AI hourly limit reached — basic parser use hua)\n"
    try:
        out = basic_parse(msg, cur)
    except Exception as e:
        raise HTTPException(400, f"Could not understand: {e!r}")
    out["reply"] = note + out["reply"]
    return out

# ---------------- GEX (gamma exposure) from Deribit options ----------------
GEXC = {}

def _gamma(S, K, sig, T):
    d1 = (np.log(S / K) + 0.5 * sig * sig * T) / (sig * np.sqrt(T))
    return np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (S * sig * np.sqrt(T))

@app.get("/api/gex")
def api_gex(currency: str = "BTC", days: int = 30):
    """Dealer gamma exposure per strike from Deribit open interest. Calls count +, puts count - (standard assumption)."""
    cur, days = currency.upper(), max(1, min(days, 365))
    if cur not in ("BTC", "ETH"):
        raise HTTPException(400, "GEX is available for BTC and ETH only")
    c = GEXC.get((cur, days))
    if c and time.time() - c[0] < 300:
        return c[1]
    try:
        r = requests.get("https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
                         params={"currency": cur, "kind": "option"}, timeout=25)
        r.raise_for_status()
        rows = r.json()["result"]
    except Exception as e:
        raise HTTPException(502, f"Deribit data error: {str(e)[:120]}")
    now = datetime.now(timezone.utc)
    K, T, IV, OI, SG, SP = [], [], [], [], [], []
    for x in rows:
        try:
            _, ex, k, ty = x["instrument_name"].split("-")
            exp = datetime.strptime(ex, "%d%b%y").replace(hour=8, tzinfo=timezone.utc)
            t = (exp - now).total_seconds() / 31536000
            iv, oi, sp = (x.get("mark_iv") or 0) / 100, x.get("open_interest") or 0, x.get("underlying_price")
            if t <= 0 or t * 365 > days or iv <= 0 or oi <= 0 or not sp:
                continue
            K.append(float(k)); T.append(t); IV.append(iv); OI.append(float(oi)); SG.append(1.0 if ty == "C" else -1.0); SP.append(float(sp))
        except Exception:
            continue
    if len(K) < 5:
        raise HTTPException(502, "Not enough option data from Deribit for this range")
    K, T, IV, OI, SG, SP = (np.array(a) for a in (K, T, IV, OI, SG, SP))
    spot = float(np.median(SP[T <= T.min() * 1.5 + 1e-9]))

    def gex(S):  # per-option dollar gamma per 1% move if the underlying were at S
        f = SP * (S / spot)
        return SG * _gamma(f, K, IV, T) * OI * S * S * 0.01

    g0 = gex(spot)
    strikes = sorted(set(K.tolist()))
    call = {k: float(g0[(K == k) & (SG > 0)].sum()) for k in strikes}
    put = {k: float(-g0[(K == k) & (SG < 0)].sum()) for k in strikes}  # magnitude
    up = [k for k in strikes if k >= spot] or strikes
    dn = [k for k in strikes if k <= spot] or strikes
    call_wall, put_wall = max(up, key=lambda k: call[k]), max(dn, key=lambda k: put[k])
    grid = spot * np.linspace(0.7, 1.3, 121)
    tot = np.array([gex(s).sum() for s in grid])
    flip = None
    cross = [i for i in range(len(grid) - 1) if tot[i] == 0 or tot[i] * tot[i + 1] < 0]
    if cross:
        i = min(cross, key=lambda j: abs(grid[j] - spot))
        flip = float(grid[i] - tot[i] * (grid[i + 1] - grid[i]) / (tot[i + 1] - tot[i])) if tot[i + 1] != tot[i] else float(grid[i])
    total = float(g0.sum())
    near = [k for k in strikes if 0.75 * spot <= k <= 1.25 * spot]
    out = dict(currency=cur, spot=round(spot, 2), days=days, asof=now.strftime("%H:%M UTC"), call_wall=call_wall, put_wall=put_wall,
               flip=None if flip is None else round(flip, 1), total_gex_m=round(total / 1e6, 2),
               regime="positive" if total > 0 else "negative",
               strikes=[dict(k=k, call=round(call[k] / 1e6, 3), put=round(put[k] / 1e6, 3), net=round((call[k] - put[k]) / 1e6, 3)) for k in near])
    GEXC[(cur, days)] = (time.time(), out)
    return out

@app.get("/")
def index():
    for p in (os.path.join(HERE, "index.html"), os.path.join(HERE, "static", "index.html")):
        if os.path.exists(p):
            return FileResponse(p)
    raise HTTPException(404, "index.html missing")
