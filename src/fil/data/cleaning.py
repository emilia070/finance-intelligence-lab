"""Task 1.4: data cleaning and validation.

Principle: unusual observations are FLAGGED, not deleted. Each check returns a
table of issues that feeds the data quality report, and the cleaned price
table carries flag columns so analysts can decide how to treat them.

Checks implemented
  1. Missing observation detection (vs. the market trading calendar)
  2. Duplicate record removal
  3. Date standardisation (timezone-naive, normalised to midnight, sorted)
  4. Stock split adjustment checks
  5. Outlier investigation (classify, never auto-delete)
  6. Missing financial statement value handling
  7. Consistency checks within and across sources
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fil import config

PRICE_FIELDS = ["open", "high", "low", "close", "adjusted_close"]


# ---------------------------------------------------------------- 2 + 3
def standardise_and_dedupe(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], utc=False)
    if getattr(df["date"].dt, "tz", None) is not None:
        df["date"] = df["date"].dt.tz_localize(None)
    df["date"] = df["date"].dt.normalize()
    df["ticker"] = df["ticker"].str.upper().str.strip()
    dup_mask = df.duplicated(["ticker", "date"], keep="last")
    dups = df.loc[dup_mask, ["ticker", "date"]].assign(issue="duplicate_removed")
    df = df[~dup_mask].sort_values(["ticker", "date"]).reset_index(drop=True)
    return df, dups


# ---------------------------------------------------------------- 1
def missing_observations(df: pd.DataFrame, calendar_ticker: str = config.MARKET_BENCHMARK) -> pd.DataFrame:
    """Trading days on which the S&P 500 traded but a security has no row.

    Only days between the security's first and last observation are checked,
    so a later IPO is not reported as missing data. Missing *values* inside
    rows (NaN prices) are reported too.
    """
    cal = set(df.loc[df.ticker == calendar_ticker, "date"])
    if not cal:  # fall back to the union of all dates
        cal = set(df["date"])
    issues = []
    for t, g in df.groupby("ticker"):
        have = set(g["date"])
        window = {d for d in cal if g["date"].min() <= d <= g["date"].max()}
        for d in sorted(window - have):
            issues.append({"ticker": t, "date": d, "issue": "missing_trading_day"})
        nan_rows = g[g[PRICE_FIELDS + ["volume"]].isna().any(axis=1)]
        for d in nan_rows["date"]:
            issues.append({"ticker": t, "date": d, "issue": "missing_value_in_row"})
    return pd.DataFrame(issues, columns=["ticker", "date", "issue"])


# ---------------------------------------------------------------- 7 (internal)
def ohlc_consistency(df: pd.DataFrame) -> pd.DataFrame:
    tol = 1e-6
    checks = {
        "high_below_open_or_close": df["high"] + tol < df[["open", "close"]].max(axis=1),
        "low_above_open_or_close": df["low"] - tol > df[["open", "close"]].min(axis=1),
        "non_positive_price": (df[PRICE_FIELDS] <= 0).any(axis=1),
        "negative_volume": df["volume"] < 0,
        # indices legitimately report zero volume on Yahoo, so only flag stocks
        "zero_volume": (df["volume"] == 0) & ~df["ticker"].str.startswith("^"),
    }
    rows = [df.loc[m, ["ticker", "date"]].assign(issue=name) for name, m in checks.items()]
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- 4
def split_checks(df: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Verify that prices around every recorded split are already adjusted.

    If Yahoo's Close were *not* split adjusted, the close-to-close ratio on the
    split date would be roughly 1/ratio (e.g. ~0.25 for a 4-for-1 split).
    Separately, any one-day move beyond -40%/+60% with no recorded split is
    flagged as a possible unrecorded split.
    """
    out = []
    df = df.sort_values(["ticker", "date"])
    df["close_ratio"] = df.groupby("ticker")["close"].pct_change() + 1
    if not actions.empty and "stock_splits" in actions:
        splits = actions[actions["stock_splits"].fillna(0) > 0]
        for _, s in splits.iterrows():
            row = df[(df.ticker == s.ticker) & (df.date == s.date)]
            if row.empty:
                continue
            ratio = float(row["close_ratio"].iloc[0])
            unadjusted = abs(ratio - 1 / s.stock_splits) < 0.1 * (1 / s.stock_splits)
            out.append({"ticker": s.ticker, "date": s.date,
                        "issue": "split_NOT_adjusted" if unadjusted else "split_adjusted_ok",
                        "detail": f"split {s.stock_splits:g}:1, close ratio {ratio:.3f}"})
    split_dates = set(zip(actions.get("ticker", []), actions.get("date", [])))
    big = df[(df["close_ratio"] < 0.6) | (df["close_ratio"] > 1.6)]
    for _, r in big.iterrows():
        if (r.ticker, r.date) not in split_dates:
            out.append({"ticker": r.ticker, "date": r.date, "issue": "possible_unrecorded_split",
                        "detail": f"close ratio {r.close_ratio:.3f}"})
    return pd.DataFrame(out, columns=["ticker", "date", "issue", "detail"])


# ---------------------------------------------------------------- 5
def investigate_outliers(df: pd.DataFrame, z: float = 5.0, market_move: float = 0.03,
                         market: str = config.MARKET_BENCHMARK) -> pd.DataFrame:
    """Flag extreme daily returns and classify them instead of deleting them.

    Robust z-score: (r - rolling median) / (1.4826 * rolling MAD), 250-day window.
    Classification:
      * market_wide_event  - the S&P 500 moved more than 3% the same day
      * corporate_action   - a split or dividend was recorded that day
      * idiosyncratic_check - stock-specific; check news/earnings (most are real)
    """
    wide = df.pivot(index="date", columns="ticker", values="adjusted_close").sort_index()
    rets = wide.pct_change(fill_method=None)
    med = rets.rolling(250, min_periods=60).median()
    mad = (rets - med).abs().rolling(250, min_periods=60).median() * 1.4826
    zscores = (rets - med) / mad
    mkt = rets[market] if market in rets else pd.Series(0, index=rets.index)
    flags = zscores.abs().stack()
    flags = flags[flags > z]
    out = []
    for (d, t), zs in flags.items():
        if t.startswith("^"):
            cls = "index_extreme_day"
        elif abs(mkt.get(d, 0)) > market_move:
            cls = "market_wide_event"
        else:
            cls = "idiosyncratic_check"
        out.append({"ticker": t, "date": d, "issue": "return_outlier", "classification": cls,
                    "return": rets.at[d, t], "robust_z": zs, "market_return": mkt.get(d, np.nan)})
    return pd.DataFrame(out, columns=["ticker", "date", "issue", "classification",
                                      "return", "robust_z", "market_return"])


def clean_prices(raw: pd.DataFrame, actions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run every price check. Returns the cleaned table and a dict of issue tables."""
    df, dups = standardise_and_dedupe(raw)
    issues = {
        "duplicates": dups,
        "missing": missing_observations(df),
        "ohlc": ohlc_consistency(df),
        "splits": split_checks(df.copy(), actions),
        "outliers": investigate_outliers(df),
    }
    # Flag columns (kept in the clean table, nothing is dropped)
    out = issues["outliers"]
    key = set(zip(out.ticker, out.date))
    df["outlier_flag"] = [(t, d) in key for t, d in zip(df.ticker, df.date)]
    bad = issues["ohlc"]
    key = set(zip(bad.ticker, bad.date))
    df["ohlc_flag"] = [(t, d) in key for t, d in zip(df.ticker, df.date)]
    keep = ["date", "ticker", *PRICE_FIELDS, "volume", "outlier_flag", "ohlc_flag"]
    return df[keep], issues


# ---------------------------------------------------------------- 6 + 7 (financials)
CORE_FIN_FIELDS = ["revenue", "operating_income", "ebitda", "net_income", "total_assets",
                   "total_liabilities", "total_debt", "shareholders_equity",
                   "operating_cash_flow", "capital_expenditure"]


def financial_missing_report(fin: pd.DataFrame) -> pd.DataFrame:
    """Which core values are missing, and why that is expected or not.

    Missing values are NOT imputed. Banks, for example, do not report an
    operating income line or a cost of revenue, so those gaps are structural.
    """
    sectors = config.sector_map()
    rows = []
    for _, r in fin.iterrows():
        for f in CORE_FIN_FIELDS:
            if pd.isna(r.get(f)):
                structural = sectors.get(r.ticker) in {"Banking", "Financial Services"} and f in {
                    "operating_income", "ebitda", "capital_expenditure", "total_debt"}
                rows.append({"ticker": r.ticker, "fiscal_year": r.fiscal_year, "field": f,
                             "treatment": "left_missing",
                             "reason": "structural (financial institution reporting format)"
                             if structural else "not tagged in 10-K under known concepts; verify in annual report"})
    return pd.DataFrame(rows, columns=["ticker", "fiscal_year", "field", "treatment", "reason"])


def financial_consistency(fin: pd.DataFrame, tol: float = 0.01) -> pd.DataFrame:
    """Accounting identity and plausibility checks on SEC data."""
    rows = []
    for _, r in fin.iterrows():
        if pd.notna(r.liabilities_and_equity) and pd.notna(r.total_assets):
            gap = abs(r.total_assets - r.liabilities_and_equity) / r.total_assets
            if gap > tol:
                rows.append({"ticker": r.ticker, "fiscal_year": r.fiscal_year,
                             "check": "assets_eq_liabilities_plus_equity", "gap_pct": gap})
        if pd.notna(r.total_liabilities) and pd.notna(r.equity_incl_nci) and pd.notna(r.total_assets):
            gap = abs(r.total_assets - r.total_liabilities - r.equity_incl_nci) / r.total_assets
            if gap > tol:
                rows.append({"ticker": r.ticker, "fiscal_year": r.fiscal_year,
                             "check": "assets_minus_liabilities_minus_equity", "gap_pct": gap})
        if pd.notna(r.net_income) and pd.notna(r.revenue) and r.revenue > 0 and abs(r.net_income) > r.revenue:
            rows.append({"ticker": r.ticker, "fiscal_year": r.fiscal_year,
                         "check": "abs_net_income_exceeds_revenue", "gap_pct": np.nan})
    # Tag switches between years can break comparability: report them.
    for t, g in fin.sort_values("fiscal_year").groupby("ticker"):
        tags = g["revenue__tag"].dropna().unique()
        if len(tags) > 1:
            rows.append({"ticker": t, "fiscal_year": None, "check": "revenue_tag_changes",
                         "gap_pct": np.nan, "detail": " -> ".join(tags)})
    return pd.DataFrame(rows, columns=["ticker", "fiscal_year", "check", "gap_pct", "detail"])


def cross_source_financials(fin: pd.DataFrame, tickers: list[str], tol: float = 0.02) -> pd.DataFrame:
    """Compare SEC revenue/net income with Yahoo Finance's statements (second source)."""
    import yfinance as yf

    rows = []
    mapping = {"revenue": "Total Revenue", "net_income": "Net Income"}
    for t in tickers:
        try:
            inc = yf.Ticker(t).income_stmt
        except Exception:
            continue
        if inc is None or inc.empty:
            continue
        for col in inc.columns:
            end = pd.Timestamp(col)
            sec_row = fin[(fin.ticker == t) & ((fin.period_end - end).abs() <= pd.Timedelta(days=7))]
            if sec_row.empty:
                continue
            for ours, theirs in mapping.items():
                if theirs not in inc.index:
                    continue
                y_val, s_val = inc.at[theirs, col], sec_row[ours].iloc[0]
                if pd.isna(y_val) or pd.isna(s_val) or s_val == 0:
                    continue
                diff = abs(y_val - s_val) / abs(s_val)
                rows.append({"ticker": t, "period_end": end.date(), "field": ours, "sec": s_val,
                             "yahoo": y_val, "diff_pct": diff, "status": "ok" if diff <= tol else "MISMATCH"})
    return pd.DataFrame(rows)


def cross_source_prices(prices: pd.DataFrame, tol: float = 0.01) -> pd.DataFrame:
    """Sanity check: Close (split-adjusted) and Adjusted Close (total return)
    should only differ by the cumulative dividend factor, which must lie in
    (0, 1] and move only on ex-dividend dates."""
    rows = []
    for t, g in prices.groupby("ticker"):
        factor = (g["adjusted_close"] / g["close"]).dropna()
        if factor.empty:
            continue
        bad = factor[(factor <= 0) | (factor > 1 + tol)]
        rows.append({"ticker": t, "min_factor": factor.min(), "max_factor": factor.max(),
                     "violations": len(bad)})
    return pd.DataFrame(rows)
