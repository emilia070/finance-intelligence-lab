"""Task 1.3: download daily market data from Yahoo Finance (via yfinance).

Raw downloads are saved untouched to data/raw/prices/ so that every cleaning
step can be audited against the original source.

Note on "Close" vs "Adjusted Close" in Yahoo data:
  * Close           - adjusted for stock splits, NOT for dividends.
  * Adjusted Close  - adjusted for splits AND dividends (total-return series).
Returns used in Modules 02-04 are always computed from Adjusted Close.
"""
from __future__ import annotations

import logging
import time

import pandas as pd

from fil import config

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "adjusted_close", "volume"]
RAW_DIR = config.DATA_RAW / "prices"


def _normalise(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Turn a yfinance frame (any version) into our long, snake_case format."""
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance >= 0.2.48 returns (field, ticker) columns even for one ticker
        level = 0 if "Close" in df.columns.get_level_values(0) else 1
        df = df.copy()
        df.columns = df.columns.get_level_values(level)
    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low", "Close": "close",
        "Adj Close": "adjusted_close", "Volume": "volume",
        "Dividends": "dividends", "Stock Splits": "stock_splits",
    })
    df.index.name = "date"
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["ticker"] = ticker
    if "adjusted_close" not in df.columns:
        raise ValueError(f"{ticker}: no adjusted close returned; check auto_adjust=False")
    return df


def download_ticker(ticker: str, start: str = config.START_DATE,
                    end: str | None = config.END_DATE, retries: int = 3) -> pd.DataFrame:
    import yfinance as yf

    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(ticker, start=start, end=end, auto_adjust=False,
                              actions=True, progress=False, threads=False)
            if raw is None or raw.empty:
                raise ValueError("empty response")
            return _normalise(raw, ticker)
        except Exception as exc:  # network hiccups, rate limits
            log.warning("%s attempt %d/%d failed: %s", ticker, attempt, retries, exc)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download {ticker} from Yahoo Finance")


def download_all(tickers: list[str], **kwargs) -> pd.DataFrame:
    """Download every ticker, save one raw CSV each, return the combined frame."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for t in tickers:
        df = download_ticker(t, **kwargs)
        df.to_csv(RAW_DIR / f"{t.replace('^', 'IDX_')}.csv", index=False)
        log.info("%s: %d rows %s -> %s", t, len(df), df.date.min().date(), df.date.max().date())
        frames.append(df)
        time.sleep(0.5)  # be polite to the free endpoint
    return pd.concat(frames, ignore_index=True)


def load_raw() -> pd.DataFrame:
    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError("No raw price files. Run scripts/run_module01.py first.")
    return pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in files], ignore_index=True)


def corporate_actions(raw: pd.DataFrame) -> pd.DataFrame:
    """Split and dividend events, kept for the split-adjustment check."""
    cols = [c for c in ("dividends", "stock_splits") if c in raw.columns]
    acts = raw[["date", "ticker", *cols]].copy()
    mask = False
    for c in cols:
        mask = mask | (acts[c].fillna(0) != 0)
    return acts[mask].reset_index(drop=True)
