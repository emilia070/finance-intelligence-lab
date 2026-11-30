"""Task 1.3: company financial statements from SEC EDGAR (XBRL "company facts").

EDGAR publishes every number tagged in 10-K/10-Q filings through a free JSON
API. We extract annual (10-K) values for a list of US-GAAP concepts.

Key design choices (documented in docs/data_dictionary.md):
  * Only annual 10-K facts are used; flows must cover a ~12-month period.
  * When a figure is restated in a later filing, the most recently filed value
    is kept (that is what the company currently reports for that year).
  * Companies use different tags for the same line item (e.g. Apple's revenue
    moved from "SalesRevenueNet" to "RevenueFromContractWithCustomer..."), so
    each metric has an ordered list of candidate tags. The tag actually used is
    stored next to the value for auditability.
  * Missing values stay missing. Derived values (EBITDA, total debt, gross
    profit) are computed only from reported components and are flagged.

SEC requires a descriptive User-Agent with contact details; set SEC_USER_AGENT
in your .env file. Rate limit: max 10 requests per second.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
import requests

from fil import config

log = logging.getLogger(__name__)
RAW_DIR = config.DATA_RAW / "sec"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# metric -> (period type, ordered candidate US-GAAP tags)
CONCEPTS: dict[str, tuple[str, list[str]]] = {
    "revenue": ("duration", [
        "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
        "RevenuesNetOfInterestExpense"]),
    "cost_of_revenue": ("duration", [
        "CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"]),
    "gross_profit": ("duration", ["GrossProfit"]),
    "operating_income": ("duration", ["OperatingIncomeLoss"]),
    "net_income": ("duration", ["NetIncomeLoss", "ProfitLoss"]),
    "depreciation_amortization": ("duration", [
        "DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet", "Depreciation"]),
    "interest_expense": ("duration", [
        "InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"]),
    "operating_cash_flow": ("duration", [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]),
    "capital_expenditure": ("duration", [
        "PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]),
    "total_assets": ("instant", ["Assets"]),
    "total_liabilities": ("instant", ["Liabilities"]),
    "shareholders_equity": ("instant", [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]),
    "equity_incl_nci": ("instant", [
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "StockholdersEquity"]),
    "liabilities_and_equity": ("instant", ["LiabilitiesAndStockholdersEquity"]),
    "current_assets": ("instant", ["AssetsCurrent"]),
    "current_liabilities": ("instant", ["LiabilitiesCurrent"]),
    "cash": ("instant", [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"]),
    "short_term_investments": ("instant", [
        "ShortTermInvestments", "MarketableSecuritiesCurrent",
        "AvailableForSaleSecuritiesDebtSecuritiesCurrent"]),
    "receivables": ("instant", ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"]),
    "inventory": ("instant", ["InventoryNet"]),
    "long_term_debt": ("instant", ["LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"]),
    "long_term_debt_noncurrent": ("instant", [
        "LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligationsNoncurrent"]),
    "long_term_debt_current": ("instant", [
        "LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"]),
    "short_term_borrowings": ("instant", ["ShortTermBorrowings", "CommercialPaper"]),
    # share count (unit = shares): used for market capitalisation in the Merton model
    "diluted_shares": ("duration:shares", ["WeightedAverageNumberOfDilutedSharesOutstanding",
                                           "WeightedAverageNumberOfSharesOutstandingBasic"]),
}


def _headers() -> dict[str, str]:
    if not config.SEC_USER_AGENT:
        raise RuntimeError(
            "Set SEC_USER_AGENT in your .env file (e.g. 'Jane Doe jane@example.com'). "
            "SEC EDGAR blocks anonymous automated requests.")
    return {"User-Agent": config.SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}


def ticker_to_cik() -> dict[str, int]:
    resp = requests.get(TICKER_MAP_URL, headers=_headers(), timeout=30)
    resp.raise_for_status()
    return {row["ticker"].upper(): int(row["cik_str"]) for row in resp.json().values()}


def download_company_facts(ticker: str, cik: int) -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{ticker}_companyfacts.json"
    resp = requests.get(FACTS_URL.format(cik=cik), headers=_headers(), timeout=60)
    resp.raise_for_status()
    path.write_text(resp.text)
    time.sleep(0.2)  # well under the 10 req/s limit
    return resp.json()


def _annual_facts(facts: dict, tag: str, period: str, unit: str = "USD") -> pd.DataFrame:
    """All annual 10-K values of one tag, de-duplicated to one value per period end."""
    node = facts.get("facts", {}).get("us-gaap", {}).get(tag)
    if not node or unit not in node.get("units", {}):
        return pd.DataFrame()
    df = pd.DataFrame(node["units"][unit])
    df = df[df["form"].astype(str).str.startswith("10-K")].copy()
    if df.empty:
        return df
    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    if period == "duration":
        if "start" not in df.columns:
            return pd.DataFrame()
        df["start"] = pd.to_datetime(df["start"])
        days = (df["end"] - df["start"]).dt.days
        df = df[(days >= 350) & (days <= 380)]
    elif "start" in df.columns:
        df = df[df["start"].isna()]
    df = df.sort_values("filed").drop_duplicates("end", keep="last")
    return df[["end", "val", "filed", "accn"]].assign(tag=tag)


def extract_financials(ticker: str, facts: dict, min_year: int) -> pd.DataFrame:
    """One row per fiscal year end with every metric and its source tag."""
    # Fiscal year ends are defined by annual net income / revenue periods.
    anchors = pd.concat([_annual_facts(facts, t, "duration")
                         for t in CONCEPTS["net_income"][1] + CONCEPTS["revenue"][1]],
                        ignore_index=True)
    if anchors.empty:
        log.warning("%s: no annual facts found", ticker)
        return pd.DataFrame()
    year_ends = sorted(anchors["end"].unique())
    out = pd.DataFrame({"period_end": pd.to_datetime(year_ends)})

    for metric, (period, tags) in CONCEPTS.items():
        values = pd.Series(np.nan, index=out.index)
        source = pd.Series(None, index=out.index, dtype=object)
        ptype, _, unit = period.partition(":")
        for tag in tags:  # priority order: earlier tags win
            f = _annual_facts(facts, tag, ptype, unit or "USD")
            if f.empty:
                continue
            # match facts to fiscal year ends (+/- 7 days tolerance for 52/53-week years)
            merged = pd.merge_asof(out[["period_end"]], f.sort_values("end"),
                                   left_on="period_end", right_on="end",
                                   direction="nearest", tolerance=pd.Timedelta(days=7))
            fill = values.isna() & merged["val"].notna()
            values[fill] = merged.loc[fill, "val"].astype(float)
            source[fill] = tag
        out[metric] = values
        out[f"{metric}__tag"] = source

    out = _derive(out)
    out.insert(0, "ticker", ticker)
    out["fiscal_year"] = out["period_end"].dt.year
    return out[out["fiscal_year"] >= min_year].reset_index(drop=True)


def _derive(df: pd.DataFrame) -> pd.DataFrame:
    """Derived metrics, each with a flag so users know they were not reported directly."""
    # Gross profit = revenue - cost of revenue, if not reported
    need = df["gross_profit"].isna() & df["revenue"].notna() & df["cost_of_revenue"].notna()
    df.loc[need, "gross_profit"] = df.loc[need, "revenue"] - df.loc[need, "cost_of_revenue"]
    df.loc[need, "gross_profit__tag"] = "DERIVED: revenue - cost_of_revenue"

    # Total liabilities = (liabilities + equity) - equity incl. NCI, if not reported
    need = df["total_liabilities"].isna() & df["liabilities_and_equity"].notna() & df["equity_incl_nci"].notna()
    df.loc[need, "total_liabilities"] = df.loc[need, "liabilities_and_equity"] - df.loc[need, "equity_incl_nci"]
    df.loc[need, "total_liabilities__tag"] = "DERIVED: liabilities_and_equity - equity_incl_nci"

    # Total debt: long-term debt incl. current portion + short-term borrowings.
    # Excludes operating lease liabilities. Bank debt definitions differ (deposits are
    # not debt), so treat bank leverage figures with care.
    lt = df["long_term_debt"]
    lt_alt = df["long_term_debt_noncurrent"] + df["long_term_debt_current"].fillna(0)
    lt_full = lt.fillna(lt_alt)
    df["total_debt"] = lt_full + df["short_term_borrowings"].fillna(0)
    df["total_debt__tag"] = np.where(
        df["total_debt"].notna(),
        np.where(lt.notna(), "DERIVED: LongTermDebt + short-term borrowings",
                 "DERIVED: LTD noncurrent + current + short-term borrowings"), None)

    # EBITDA = EBIT + depreciation & amortisation (only if both reported)
    df["ebitda"] = df["operating_income"] + df["depreciation_amortization"]
    df["ebitda__tag"] = np.where(df["ebitda"].notna(), "DERIVED: operating_income + D&A", None)

    # Free cash flow (capex reported as a positive payment)
    df["free_cash_flow"] = df["operating_cash_flow"] - df["capital_expenditure"]
    return df


def download_all(tickers: list[str], min_year: int | None = None) -> pd.DataFrame:
    min_year = min_year or (pd.Timestamp(config.START_DATE).year)
    cik_map = ticker_to_cik()
    frames = []
    for t in tickers:
        key = t.replace(".", "-")
        if key not in cik_map:
            log.warning("%s not found in SEC ticker map", t)
            continue
        facts = download_company_facts(t, cik_map[key])
        df = extract_financials(t, facts, min_year)
        df.insert(1, "cik", cik_map[key])
        log.info("SEC %s: %d fiscal years", t, len(df))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_raw_facts(ticker: str) -> dict:
    return json.loads((RAW_DIR / f"{ticker}_companyfacts.json").read_text())
