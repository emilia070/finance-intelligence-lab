"""Task 1.1: macroeconomic indicators from FRED (Federal Reserve Bank of St. Louis).

Uses the public CSV endpoint, which needs no API key:
    https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>
FRED marks missing observations (e.g. bond-market holidays) with ".", which
are converted to NaN and kept as missing rather than filled.
"""
from __future__ import annotations

import io
import logging

import pandas as pd
import requests

from fil import config

log = logging.getLogger(__name__)
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
RAW_DIR = config.DATA_RAW / "fred"


def download_series(series_id: str, start: str = config.START_DATE) -> pd.DataFrame:
    resp = requests.get(URL, params={"id": series_id, "cosd": start}, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), na_values=["."])
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["indicator"] = series_id
    return df[df["date"] >= start][["date", "indicator", "value"]]


def download_all(series: dict[str, str] = config.FRED_SERIES) -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for sid in series:
        df = download_series(sid)
        df.to_csv(RAW_DIR / f"{sid}.csv", index=False)
        log.info("FRED %s: %d observations", sid, len(df))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
