"""Task 1.5: load the cleaned datasets into PostgreSQL (or SQLite fallback).

The database is rebuilt from scratch on every run (schema.sql drops and
recreates every table), which makes it fully reproducible from raw files.
"""
from __future__ import annotations

import logging
import re

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from fil import config

log = logging.getLogger(__name__)
SCHEMA = config.ROOT / "sql" / "schema.sql"


def get_engine(url: str | None = None) -> Engine:
    return create_engine(url or config.DATABASE_URL, future=True)


def create_schema(engine: Engine) -> None:
    sql = SCHEMA.read_text()
    sql = re.sub(r"--[^\n]*", "", sql)
    statements = [s.strip() for s in sql.split(";") if s.strip()]
    with engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS v_prices_with_company"))
        for stmt in statements:
            conn.execute(text(stmt))


def companies_table(cik_map: dict[str, int] | None = None) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(config.UNIVERSE + config.PAIR_EXTRAS, start=1):
        rows.append({"company_id": i, "company_name": c.name, "ticker": c.ticker,
                     "sector": c.sector, "industry": c.industry, "security_type": "equity",
                     "in_core_universe": c in config.UNIVERSE,
                     "cik": (cik_map or {}).get(c.ticker)})
    for j, (t, name) in enumerate(config.BENCHMARKS.items(), start=len(rows) + 1):
        rows.append({"company_id": j, "company_name": name, "ticker": t, "sector": "Benchmark",
                     "industry": "Index" if t.startswith("^") else "ETF",
                     "security_type": "index" if t.startswith("^") else "etf",
                     "in_core_universe": False, "cik": None})
    return pd.DataFrame(rows)


FIN_COLUMN_MAP = {"period_end": "reporting_period", "operating_income": "ebit",
                  "shareholders_equity": "equity"}
FIN_DB_COLUMNS = ["company_id", "reporting_period", "fiscal_year", "revenue", "cost_of_revenue",
                  "gross_profit", "ebit", "depreciation_amortization", "ebitda", "interest_expense",
                  "net_income", "total_assets", "current_assets", "cash", "short_term_investments",
                  "receivables", "inventory", "total_liabilities", "current_liabilities",
                  "total_debt", "equity", "operating_cash_flow", "capital_expenditure",
                  "free_cash_flow", "diluted_shares"]


def load_all(engine: Engine, companies: pd.DataFrame, prices: pd.DataFrame,
             financials: pd.DataFrame, macro: pd.DataFrame, actions: pd.DataFrame,
             issues: pd.DataFrame) -> None:
    create_schema(engine)
    fin = financials.rename(columns=FIN_COLUMN_MAP).merge(
        companies[["ticker", "company_id"]], on="ticker")[FIN_DB_COLUMNS]
    catalog = pd.DataFrame([{"indicator": k, "description": v, "source": "FRED"}
                            for k, v in config.FRED_SERIES.items()])
    tables = [
        ("companies", companies),
        ("stock_prices", prices),
        ("financial_statements", fin),
        ("indicator_catalog", catalog),
        ("economic_indicators", macro[["date", "indicator", "value"]]),
        ("corporate_actions", actions[[c for c in ["date", "ticker", "dividends", "stock_splits"]
                                       if c in actions.columns]]),
        ("data_quality_issues", issues),
    ]
    with engine.begin() as conn:
        for name, df in tables:
            df.to_sql(name, conn, if_exists="append", index=False, chunksize=5000)
            log.info("loaded %-22s %8d rows", name, len(df))


# ------------------------------------------------------------------ readers
# Every later module gets its data through these functions, so the database
# is the single source of truth.
def read_prices(engine: Engine | None = None, field: str = "adjusted_close",
                tickers: list[str] | None = None) -> pd.DataFrame:
    """Wide table: index = date, columns = tickers."""
    engine = engine or get_engine()
    df = pd.read_sql("SELECT date, ticker, " + field + " AS v FROM stock_prices", engine,
                     parse_dates=["date"])
    wide = df.pivot(index="date", columns="ticker", values="v").sort_index()
    return wide[tickers] if tickers else wide


def read_prices_long(engine: Engine | None = None) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM stock_prices", engine or get_engine(), parse_dates=["date"])


def read_financials(engine: Engine | None = None) -> pd.DataFrame:
    q = ("SELECT c.ticker, c.company_name, c.sector, f.* FROM financial_statements f "
         "JOIN companies c ON c.company_id = f.company_id")
    return pd.read_sql(q, engine or get_engine(), parse_dates=["reporting_period"])


def read_macro(engine: Engine | None = None) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM economic_indicators", engine or get_engine(), parse_dates=["date"])
    return df.pivot(index="date", columns="indicator", values="value").sort_index()


def read_companies(engine: Engine | None = None) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM companies", engine or get_engine())


def risk_free_daily(engine: Engine | None = None) -> pd.Series:
    """Daily risk-free rate from the 3-month T-bill (annual % -> daily decimal)."""
    macro = read_macro(engine)
    rf = macro[config.RISK_FREE_SERIES].ffill() / 100
    return rf / config.TRADING_DAYS
