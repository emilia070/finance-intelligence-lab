"""Central configuration: investment universe, dates, paths and assumptions.

Every module imports its settings from here so that a single change (for
example a new start date) flows through the whole platform reproducibly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]             # repository root
# Outputs can be redirected (the automated tests use a temporary folder).
WORK = Path(os.getenv("FIL_WORK_DIR", ROOT))
DATA_RAW = WORK / "data" / "raw"
DATA_PROCESSED = WORK / "data" / "processed"
DATA_EXPORTS = WORK / "data" / "exports"          # Power BI feeds
REFERENCE = ROOT / "data" / "reference"
REPORTS = WORK / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
EXCEL = WORK / "excel"

for _p in (DATA_RAW, DATA_PROCESSED, DATA_EXPORTS, FIGURES, TABLES, EXCEL):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Dates. Five full years of history plus the current year to date.
# --------------------------------------------------------------------------
START_DATE = os.getenv("FIL_START_DATE", "2019-01-01")
END_DATE = os.getenv("FIL_END_DATE")  # None = up to the latest available day

# Research split for Module 03: everything after this date is a true
# out-of-sample holdout that is never used for model or parameter selection.
HOLDOUT_START = os.getenv("FIL_HOLDOUT_START", "2024-07-01")


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    sector: str      # sector as defined in the project plan
    industry: str


# Task 1.2: the 15-company research universe.
UNIVERSE: list[Company] = [
    Company("AAPL", "Apple Inc.", "Technology", "Consumer Electronics"),
    Company("MSFT", "Microsoft Corporation", "Technology", "Software"),
    Company("NVDA", "NVIDIA Corporation", "Technology", "Semiconductors"),
    Company("GOOGL", "Alphabet Inc.", "Communication", "Internet Content & Information"),
    Company("META", "Meta Platforms, Inc.", "Communication", "Internet Content & Information"),
    Company("AMZN", "Amazon.com, Inc.", "E-commerce", "Internet Retail"),
    Company("JPM", "JPMorgan Chase & Co.", "Banking", "Diversified Banks"),
    Company("GS", "The Goldman Sachs Group, Inc.", "Banking", "Investment Banking & Brokerage"),
    Company("BLK", "BlackRock, Inc.", "Financial Services", "Asset Management"),
    Company("MS", "Morgan Stanley", "Financial Services", "Investment Banking & Brokerage"),
    Company("LLY", "Eli Lilly and Company", "Healthcare", "Pharmaceuticals"),
    Company("JNJ", "Johnson & Johnson", "Healthcare", "Pharmaceuticals"),
    Company("KO", "The Coca-Cola Company", "Consumer", "Beverages"),
    Company("WMT", "Walmart Inc.", "Consumer", "Discount Stores"),
    Company("TSLA", "Tesla, Inc.", "Automotive", "Automobile Manufacturers"),
]

# Extra securities used only for the statistical-arbitrage pairs (Task 3.4).
PAIR_EXTRAS: list[Company] = [
    Company("PEP", "PepsiCo, Inc.", "Consumer", "Beverages"),
    Company("V", "Visa Inc.", "Financial Services", "Transaction & Payment Processing"),
    Company("MA", "Mastercard Incorporated", "Financial Services", "Transaction & Payment Processing"),
]

CANDIDATE_PAIRS: list[tuple[str, str]] = [
    ("KO", "PEP"), ("V", "MA"), ("JPM", "GS"), ("GS", "MS"),
    ("GOOGL", "META"), ("LLY", "JNJ"), ("MSFT", "AAPL"),
]

# Benchmarks. MSCI World index levels are not freely redistributed, so the
# iShares MSCI World ETF (URTH) is used as a clearly labelled proxy.
BENCHMARKS: dict[str, str] = {
    "^GSPC": "S&P 500 Index",
    "^NDX": "Nasdaq-100 Index",
    "URTH": "iShares MSCI World ETF (proxy for MSCI World)",
}
MARKET_BENCHMARK = "^GSPC"

# FRED macro series (Task 1.1). No API key needed for the CSV endpoint.
FRED_SERIES: dict[str, str] = {
    "DGS3MO": "3-Month Treasury Constant Maturity Rate (%)",
    "DGS2": "2-Year Treasury Constant Maturity Rate (%)",
    "DGS10": "10-Year Treasury Constant Maturity Rate (%)",
    "T10Y2Y": "10-Year minus 2-Year Treasury Spread (%)",
    "FEDFUNDS": "Effective Federal Funds Rate (%)",
    "CPIAUCSL": "CPI for All Urban Consumers (index 1982-84=100)",
    "UNRATE": "Unemployment Rate (%)",
    "GDPC1": "Real Gross Domestic Product (billions of chained 2017 USD)",
    "BAA10Y": "Moody's Baa Corporate Bond Yield minus 10-Year Treasury (%)",
    "VIXCLS": "CBOE Volatility Index: VIX",
}
RISK_FREE_SERIES = "DGS3MO"

# Companies used for corporate financial analysis (Task 4.2). Banks and asset
# managers are excluded because liquidity and leverage ratios such as the
# current ratio or net debt/EBITDA are not meaningful for them.
RATIO_COMPANIES = ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "LLY", "JNJ", "KO", "WMT"]

# --------------------------------------------------------------------------
# Portfolio and trading assumptions (Modules 02 and 03)
# --------------------------------------------------------------------------
TRADING_DAYS = 252
INITIAL_CAPITAL = 100_000_000          # EUR 100m (Task 2.6)
MAX_WEIGHT = 0.15
MIN_WEIGHT = 0.02
MAX_SECTOR_WEIGHT = 0.35
COMMISSION_BPS = 5.0                   # 0.05% per trade, institutional level
SLIPPAGE_BPS = 5.0                     # 0.05% price impact per trade

# --------------------------------------------------------------------------
# External services
# --------------------------------------------------------------------------
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "")
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{DATA_PROCESSED / 'finance_lab.sqlite'}"


def tickers(include_pairs: bool = False) -> list[str]:
    extra = [c.ticker for c in PAIR_EXTRAS] if include_pairs else []
    return [c.ticker for c in UNIVERSE] + extra


def sector_map(include_pairs: bool = True) -> dict[str, str]:
    comps = UNIVERSE + (PAIR_EXTRAS if include_pairs else [])
    return {c.ticker: c.sector for c in comps}
