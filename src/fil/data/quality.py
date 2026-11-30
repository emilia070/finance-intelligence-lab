"""Data quality report generator (Module 01 deliverable)."""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from fil import config


def combine_issues(price_issues: dict[str, pd.DataFrame], fin_missing: pd.DataFrame,
                   fin_consistency: pd.DataFrame) -> pd.DataFrame:
    """Flatten every check into the data_quality_issues table format."""
    rows = []
    for check, df in price_issues.items():
        for _, r in df.iterrows():
            detail = r.get("detail")
            if check == "outliers":
                detail = (f"{r['classification']}; return={r['return']:.2%}; z={r['robust_z']:.1f}; "
                          f"S&P500 same day={r['market_return']:.2%}")
            rows.append({"check_name": f"prices.{check}", "ticker": r["ticker"], "date": r["date"],
                         "issue": r["issue"], "detail": None if pd.isna(detail) else str(detail)})
    for _, r in fin_missing.iterrows():
        rows.append({"check_name": "financials.missing", "ticker": r.ticker, "date": None,
                     "issue": f"missing_{r.field}", "detail": f"FY{r.fiscal_year}: {r.reason}"})
    for _, r in fin_consistency.iterrows():
        rows.append({"check_name": "financials.consistency", "ticker": r.ticker, "date": None,
                     "issue": r.check, "detail": f"FY{r.fiscal_year} gap={r.gap_pct:.2%}"
                     if pd.notna(r.gap_pct) else str(r.get("detail", ""))})
    out = pd.DataFrame(rows, columns=["check_name", "ticker", "date", "issue", "detail"])
    out.insert(0, "issue_id", range(1, len(out) + 1))
    return out


def _md(df: pd.DataFrame, max_rows: int = 40) -> str:
    if df is None or df.empty:
        return "_None found._\n"
    body = df.head(max_rows).to_markdown(index=False) if hasattr(df, "to_markdown") else df.head(max_rows).to_string()
    more = f"\n\n_{len(df) - max_rows} more rows in the CSV._" if len(df) > max_rows else ""
    return body + more + "\n"


def write_report(prices: pd.DataFrame, fin: pd.DataFrame, macro: pd.DataFrame,
                 price_issues: dict[str, pd.DataFrame], fin_missing: pd.DataFrame,
                 fin_consistency: pd.DataFrame, cross_fin: pd.DataFrame,
                 cross_px: pd.DataFrame) -> str:
    cov = prices.groupby("ticker").agg(first=("date", "min"), last=("date", "max"), rows=("date", "size"))
    cov["years"] = ((cov["last"] - cov["first"]).dt.days / 365.25).round(2)
    cov["first"], cov["last"] = cov["first"].dt.date, cov["last"].dt.date
    out = price_issues["outliers"]
    out_summary = (out.groupby("classification").size().rename("count").reset_index()
                   if not out.empty else pd.DataFrame())
    fin_cov = fin.groupby("ticker").agg(first_fy=("fiscal_year", "min"), last_fy=("fiscal_year", "max"),
                                        years=("fiscal_year", "nunique")).reset_index()
    tag_use = []
    for col in [c for c in fin.columns if c.endswith("__tag")]:
        counts = fin[col].value_counts()
        for tag, n in counts.items():
            tag_use.append({"metric": col.replace("__tag", ""), "source_tag": tag, "rows": n})

    lines = [
        "# Data Quality Report (Module 01)",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M} from the files in data/raw/. Re-run "
        "`python scripts/run_module01.py` to refresh._\n",
        "## 1. Coverage",
        f"* Market data: {prices.ticker.nunique()} securities, {len(prices):,} daily rows, "
        f"{prices.date.min():%Y-%m-%d} to {prices.date.max():%Y-%m-%d}.",
        f"* Financial statements: {fin.ticker.nunique()} companies, {len(fin)} company-years.",
        f"* Macro: {macro.indicator.nunique()} FRED series, {len(macro):,} observations.\n",
        "### Market data coverage by security", _md(cov.reset_index(), 30),
        "### Financial statement coverage", _md(fin_cov, 30),
        "## 2. Duplicates removed", f"{len(price_issues['duplicates'])} duplicate (ticker, date) rows removed.\n",
        "## 3. Missing observations",
        "Checked against the S&P 500 trading calendar, within each security's own date range.\n",
        _md(price_issues["missing"].groupby(["ticker", "issue"]).size().rename("count").reset_index()
            if not price_issues["missing"].empty else pd.DataFrame()),
        "## 4. OHLC and price validity", _md(price_issues["ohlc"]),
        "## 5. Stock split adjustment checks",
        "For each split Yahoo records, the close-to-close ratio on the split date is compared with "
        "1/split ratio. `split_adjusted_ok` means the history is already adjusted.\n",
        _md(price_issues["splits"]),
        "## 6. Outlier investigation",
        "Extreme daily returns (robust z-score > 5) are flagged and classified, **never deleted**. "
        "`market_wide_event` = the S&P 500 also moved more than 3% that day (e.g. March 2020). "
        "`idiosyncratic_check` = stock-specific; most are real events such as earnings releases "
        "and should be confirmed against news before any treatment.\n",
        _md(out_summary), _md(out.sort_values("robust_z", ascending=False) if not out.empty else out, 25),
        "## 7. Financial statements: missing values",
        "Values are not imputed. Gaps for banks and asset managers are mostly structural "
        "(no operating income or capex line in their reporting format).\n",
        _md(fin_missing.groupby(["field", "reason"]).size().rename("count").reset_index()
            if not fin_missing.empty else fin_missing),
        "## 8. Financial statements: consistency checks", _md(fin_consistency),
        "### XBRL tags used per metric (auditability)", _md(pd.DataFrame(tag_use), 80),
        "## 9. Cross-source checks",
        "### SEC EDGAR vs Yahoo Finance (revenue and net income, 2% tolerance)",
        _md(cross_fin), "### Close vs Adjusted Close dividend factor", _md(cross_px),
        "## 10. Manual verification against annual reports",
        "Pick at least one year per company and compare revenue, net income and total assets "
        "with the figures printed in the 10-K / annual report. Record them in "
        "`data/reference/manual_checks.csv` and run `python scripts/run_module01.py --verify`.\n",
    ]
    report = "\n".join(lines)
    (config.REPORTS / "data_quality_report.md").write_text(report)
    return report
