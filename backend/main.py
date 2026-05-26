from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from datetime import datetime, timedelta
import threading
import time
import requests
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

# ── EODHD Config ──────────────────────────────────────────────────────────────
# Get your API token from https://eodhd.com/r/api-documentation
EODHD_API_TOKEN = "6a01d9bb03ae95.33277051"
EODHD_BASE_URL  = "https://eodhd.com/api/eod"

# ── Local cache ───────────────────────────────────────────────────────────────
# Stores {ticker: (timestamp, DataFrame)} — expires after 24 hours
import time as _time
_cache: dict = {}
_cache_lock = threading.Lock()
_CACHE_TTL  = 86400  # 24 hours in seconds

def cache_get(ticker: str) -> pd.DataFrame | None:
    with _cache_lock:
        if ticker in _cache:
            ts, df = _cache[ticker]
            if _time.time() - ts < _CACHE_TTL:
                return df.copy()
            del _cache[ticker]
    return None

def cache_set(ticker: str, df: pd.DataFrame):
    with _cache_lock:
        _cache[ticker] = (_time.time(), df.copy())

# ── Ticker format conversion ──────────────────────────────────────────────────
def to_eodhd_code(ticker: str) -> str:
    """
    Convert standard ticker to EODHD code format.
    0005.HK   → 0005.HK
    1155.KL   → 1155.KLSE
    0821EA.KL → 0821EA.KLSE
    AAPL      → AAPL.US
    """
    if ticker.endswith(".HK"):
        return ticker
    elif ticker.endswith(".KL"):
        return ticker.replace(".KL", ".KLSE")
    else:
        return f"{ticker}.US"

# ── Data fetch ────────────────────────────────────────────────────────────────
def _fetch_from_eodhd(ticker: str, lookback: int) -> pd.DataFrame | None:
    """
    Try to fetch from EODHD.
    Returns a DataFrame on success, None if the ticker is unknown (404)
    or has no historical data, raises on other HTTP errors.
    """
    code       = to_eodhd_code(ticker)
    end_date   = datetime.today().strftime("%Y-%m-%d")
    start_date = (datetime.today() - timedelta(days=lookback + 120)).strftime("%Y-%m-%d")

    resp = requests.get(
        f"{EODHD_BASE_URL}/{code}",
        params={
            "api_token": EODHD_API_TOKEN,
            "fmt":       "json",
            "from":      start_date,
            "to":        end_date,
            "period":    "d",
        },
        timeout=30,
    )

    # 404 → ticker not in EODHD at all
    if resp.status_code == 404:
        return None

    resp.raise_for_status()
    data = resp.json()

    # Empty array → ticker exists in EODHD but has no history yet
    if not data:
        return None

    df = pd.DataFrame(data)[["date", "close", "volume"]].copy()
    df.columns = ["Date", "Close", "Volume"]
    df["Date"]   = pd.to_datetime(df["Date"])
    df["Close"]  = pd.to_numeric(df["Close"],  errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    df = df.set_index("Date").dropna().tail(lookback)
    return df if len(df) >= 1 else None


def _fetch_from_yahoo(ticker: str, lookback: int) -> pd.DataFrame | None:
    """
    Fetch daily OHLCV from Yahoo Finance for .KL (Bursa) tickers.
    The Yahoo ticker keeps the .KL suffix unchanged.
    Returns a DataFrame on success, None if no data found.
    """
    # Normalise to Yahoo format: 0821EA.KL stays as-is; bare 0821EA → 0821EA.KL
    if ticker.endswith(".KL"):
        yf_symbol = ticker
    elif ticker.endswith(".KLSE"):
        yf_symbol = ticker.replace(".KLSE", ".KL")
    else:
        return None  # only fall back to Yahoo for Bursa tickers

    start_date = (datetime.today() - timedelta(days=lookback + 120)).strftime("%Y-%m-%d")
    end_date   = datetime.today().strftime("%Y-%m-%d")

    hist = yf.download(
        yf_symbol,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )

    if hist.empty:
        return None

    # yfinance returns multi-level columns when downloading single ticker
    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = hist.columns.get_level_values(0)

    hist = hist[["Close", "Volume"]].copy()
    hist.index = pd.to_datetime(hist.index)
    hist["Close"]  = pd.to_numeric(hist["Close"],  errors="coerce")
    hist["Volume"] = pd.to_numeric(hist["Volume"], errors="coerce")
    hist = hist.dropna().tail(lookback)
    return hist if len(hist) >= 1 else None


def get_history(ticker: str, lookback: int = 252) -> pd.DataFrame:
    """
    Fetch daily OHLCV with automatic source fallback:
      1. Local 24-hour cache
      2. EODHD REST API (primary)
      3. Yahoo Finance (fallback for .KL tickers not covered by EODHD)
    Returns DataFrame with Close, Volume columns (indexed by Date).
    Raises ValueError if no data is available from any source.
    """
    cached = cache_get(ticker)
    if cached is not None:
        return cached.tail(lookback)

    # ── Primary: EODHD ────────────────────────────────────────────────────────
    df = _fetch_from_eodhd(ticker, lookback)

    # ── Fallback: Yahoo Finance (Bursa tickers only) ──────────────────────────
    if df is None:
        is_bursa = ticker.endswith(".KL") or ticker.endswith(".KLSE")
        if is_bursa:
            df = _fetch_from_yahoo(ticker, lookback)
            if df is not None:
                source_tag = "Yahoo Finance"  # noqa: F841 (informational)
        if df is None:
            if is_bursa:
                raise ValueError(
                    f"No data available for {ticker} on EODHD or Yahoo Finance. "
                    "The ETF may be too new, delisted, or not yet covered by either source."
                )
            else:
                raise ValueError(
                    f"No data returned for {ticker} on EODHD. "
                    "Verify the ticker symbol and exchange suffix (e.g. AAPL, 0005.HK)."
                )

    if len(df) < 30:
        raise ValueError(
            f"Only {len(df)} bars available for {ticker} — need at least 30 for MR tests."
        )

    cache_set(ticker, df)
    return df

# ── MR Test Functions ─────────────────────────────────────────────────────────
def hurst_rs(prices: np.ndarray) -> float:
    if len(prices) < 20:
        return np.nan
    lr = np.diff(np.log(prices))
    sizes, s = [], 10
    while s <= len(lr) // 2:
        sizes.append(s)
        s = max(s + 1, int(s * 1.5))
    if len(sizes) < 3:
        return np.nan
    log_n, log_rs = [], []
    for size in sizes:
        nb = len(lr) // size
        if nb < 1:
            continue
        rs_vals = []
        for b in range(nb):
            bl    = lr[b*size:(b+1)*size]
            s_std = bl.std(ddof=1)
            if s_std == 0:
                continue
            cd = np.cumsum(bl - bl.mean())
            rs_vals.append((cd.max() - cd.min()) / s_std)
        if rs_vals:
            log_n.append(np.log(size))
            log_rs.append(np.log(np.mean(rs_vals)))
    if len(log_n) < 3:
        return np.nan
    return float(round(np.polyfit(log_n, log_rs, 1)[0], 4))

def adf_pvalue(prices: np.ndarray) -> float:
    try:
        return float(round(adfuller(np.log(prices), autolag="AIC")[1], 4))
    except Exception:
        return np.nan

def half_life_ou(prices: np.ndarray) -> float:
    lp = np.log(prices)
    y, x = np.diff(lp), lp[:-1]
    xc = np.column_stack([np.ones(len(x)), x])
    try:
        beta = np.linalg.lstsq(xc, y, rcond=None)[0]
        lam  = beta[1]
        return float("inf") if lam >= 0 else float(round(-np.log(2) / lam, 2))
    except Exception:
        return np.nan

def variance_ratio(prices: np.ndarray, q: int = 2) -> float:
    lp = np.log(prices)
    r1 = np.diff(lp)
    rq = lp[q:] - lp[:-q]
    v1 = r1.var(ddof=1)
    return np.nan if v1 == 0 else float(round(rq.var(ddof=1) / (q * v1), 4))

def safe(v):
    return None if (
        v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v)))
    ) else v

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Chan MR Scanner — EODHD")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Models ────────────────────────────────────────────────────────────────────
class ScanRequest(BaseModel):
    tickers: list[str]
    lookback: int = 252
    price_min: Optional[float] = None
    price_max: Optional[float] = None
    vol_min: float = 500_000
    hurst_max: float = 0.50
    adf_max: float = 0.05
    hl_min: float = 5.0
    hl_max: float = 50.0
    vr_max: float = 1.0

class TickerResult(BaseModel):
    ticker: str
    name: str
    price: float
    currency: str
    avg_volume: float
    bars: int
    hurst: Optional[float]
    adf_pvalue: Optional[float]
    halflife: Optional[float]
    variance_ratio: Optional[float]
    hurst_ok: bool
    adf_ok: bool
    hl_ok: bool
    vr_ok: bool
    price_ok: bool
    vol_ok: bool
    pass_all: bool
    error: Optional[str] = None

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status":  "ok",
        "service": "Chan MR Scanner — EODHD",
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/scan", response_model=list[TickerResult])
def scan(req: ScanRequest):
    results = []
    for ticker in req.tickers:
        try:
            time.sleep(0.2)  # gentle throttle between EODHD requests
            df      = get_history(ticker, lookback=req.lookback)
            closes  = df["Close"].values.astype(float)
            volumes = df["Volume"].values.astype(float)
            price   = float(closes[-1])

            # 30-bar avg vol, filter zero/bad days
            valid_vol = volumes[volumes > 100]
            avg_vol   = float(valid_vol[-30:].mean()) if len(valid_vol) >= 5 else 0.0

            currency = (
                "HKD" if ticker.endswith(".HK") else
                "MYR" if ticker.endswith(".KL") else
                "USD"
            )

            h  = hurst_rs(closes)
            p  = adf_pvalue(closes)
            hl = half_life_ou(closes)
            vr = variance_ratio(closes, q=2)

            h_ok  = h  is not None and not np.isnan(h)  and h  < req.hurst_max
            p_ok  = p  is not None and not np.isnan(p)  and p  < req.adf_max
            hl_ok = (hl is not None and not np.isnan(hl)
                     and np.isfinite(hl) and req.hl_min <= hl <= req.hl_max)
            vr_ok = vr is not None and not np.isnan(vr) and vr < req.vr_max
            pr_ok = (
                (req.price_min is None or price >= req.price_min) and
                (req.price_max is None or price <= req.price_max)
            )
            vo_ok = avg_vol >= req.vol_min

            results.append(TickerResult(
                ticker=ticker, name=ticker,
                price=round(price, 3), currency=currency,
                avg_volume=round(avg_vol, 0), bars=len(df),
                hurst=safe(h), adf_pvalue=safe(p),
                halflife=safe(hl), variance_ratio=safe(vr),
                hurst_ok=h_ok, adf_ok=p_ok, hl_ok=hl_ok, vr_ok=vr_ok,
                price_ok=pr_ok, vol_ok=vo_ok,
                pass_all=h_ok and p_ok and hl_ok and vr_ok and pr_ok and vo_ok,
            ))

        except Exception as e:
            results.append(TickerResult(
                ticker=ticker, name=ticker, price=0, currency="",
                avg_volume=0, bars=0,
                hurst=None, adf_pvalue=None, halflife=None, variance_ratio=None,
                hurst_ok=False, adf_ok=False, hl_ok=False, vr_ok=False,
                price_ok=False, vol_ok=False, pass_all=False,
                error=str(e).replace(EODHD_API_TOKEN, "***")
            ))

    return results

@app.get("/debug/{ticker}")
def debug_ticker(ticker: str, lookback: int = 30):
    """Debug: fetch data for a ticker and show source + diagnostics."""
    try:
        # Detect actual source by probing EODHD first
        eodhd_df = _fetch_from_eodhd(ticker, lookback + 10)
        if eodhd_df is not None and len(eodhd_df) >= 1:
            source = "EODHD"
            df = eodhd_df.tail(lookback)
        else:
            yf_df = _fetch_from_yahoo(ticker, lookback + 10)
            if yf_df is not None and len(yf_df) >= 1:
                source = "Yahoo Finance"
                df = yf_df.tail(lookback)
            else:
                return {
                    "ticker":      ticker,
                    "eodhd_code":  to_eodhd_code(ticker),
                    "source":      "none",
                    "error":       "No data found on EODHD or Yahoo Finance",
                }

        volumes = df["Volume"].values.astype(float)
        closes  = df["Close"].values.astype(float)
        return {
            "ticker":         ticker,
            "eodhd_code":     to_eodhd_code(ticker),
            "source":         source,
            "bars":           len(df),
            "last_close":     round(float(closes[-1]), 4),
            "last_5_closes":  [round(float(c), 4) for c in closes[-5:]],
            "last_5_volumes": [int(v) for v in volumes[-5:]],
            "avg_vol_30":     round(float(volumes[-30:].mean()), 0),
            "avg_vol_10":     round(float(volumes[-10:].mean()), 0),
            "max_vol":        int(volumes.max()),
            "min_vol":        int(volumes.min()),
        }
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}

@app.get("/cache")
def cache_status():
    """Show cached tickers and their age."""
    with _cache_lock:
        now = _time.time()
        return {
            "cached_tickers": len(_cache),
            "entries": [
                {
                    "ticker":           t,
                    "age_minutes":      round((now - ts) / 60, 1),
                    "expires_in_hours": round((_CACHE_TTL - (now - ts)) / 3600, 1),
                    "bars":             len(df),
                }
                for t, (ts, df) in _cache.items()
            ]
        }

@app.get("/cache/clear")
def cache_clear():
    """Clear the cache (forces fresh fetch on next scan)."""
    with _cache_lock:
        n = len(_cache)
        _cache.clear()
    return {"status": "cleared", "entries_removed": n}

@app.get("/tickers/{market}")
def get_tickers(market: str):
    TICKERS = {
        # Shariah-compliant ETFs listed on HKEX
        "HK": [
            "2800.HK",  # Tracker Fund of Hong Kong (HSI)
            "3037.HK",  # CSOP Hang Seng Index ETF
            "2828.HK",  # Hang Seng H-Share Index ETF
            "3010.HK",  # iShares MSCI China ETF
            "2823.HK",  # iShares FTSE A50 China ETF
            "3115.HK",  # iShares Core MSCI Asia ex Japan ETF
            "2836.HK",  # iShares Core S&P BSE SENSEX India ETF
            "3109.HK",  # CSOP MSCI T50 ETF
            "2834.HK",  # iShares Core MSCI Pacific ex Japan ETF
            "9067.HK",  # CSOP US Dollar Money Market ETF
        ],
        # Bursa Malaysia Shariah i-ETFs
        # EODHD covers 0827EA / 0828EA; the rest fall back to Yahoo Finance.
        # 0826EA has no data on either source and is excluded.
        "MY": [
            "0821EA.KL",  # (Yahoo Finance fallback)
            "0824EA.KL",  # (Yahoo Finance fallback)
            "0827EA.KL",  # Eq8 DJ US Titans 50
            "0828EA.KL",  # TradePlus Shariah Gold Tracker
            "0839EA.KL",  # (Yahoo Finance fallback)
        ],
        # US-listed Shariah-compliant ETFs
        "US": [
            "SPUS",   # SP Funds S&P 500 Sharia ETF
            "HLAL",   # Wahed FTSE USA Shariah ETF
            "SPTE",   # SP Funds S&P Global Technology Shariah ETF
            "SPWO",   # SP Funds Global Ex-US Developed Shariah ETF
            "SPSK",   # SP Funds Dow Jones Global Sukuk ETF
            "ISDE",   # iShares MSCI EM Islamic ETF
            "IGDA",   # iShares MSCI World Islamic ETF
            "ISDW",   # iShares MSCI World Islamic UCITS ETF (USD)
            "AMAGX",  # Amana Growth Fund (Shariah)
            "MNZL",   # Manzil Russell Halal USA Broad Market ETF
        ],
    }
    market = market.upper()
    if market not in TICKERS:
        raise HTTPException(status_code=404, detail="Market not found")
    return {"market": market, "tickers": TICKERS[market]}
