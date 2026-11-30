"""Task 4.2: corporate financial ratio analysis.

Average balances (average of opening and closing) are used for return and
turnover ratios; the first year uses the closing balance only (flagged).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _avg(g: pd.DataFrame, col: str) -> pd.Series:
    prev = g[col].shift(1)
    return ((g[col] + prev) / 2).fillna(g[col])


def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return out.where((b != 0) & b.notna())


def compute_ratios(fin: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t, g in fin.sort_values("reporting_period").groupby("ticker"):
        g = g.copy()
        r = pd.DataFrame({"ticker": t, "fiscal_year": g["fiscal_year"], "sector": g.get("sector")})
        # Liquidity
        r["current_ratio"] = _div(g.current_assets, g.current_liabilities)
        r["quick_ratio"] = _div(g.current_assets - g.inventory.fillna(0), g.current_liabilities)
        # Profitability
        r["gross_margin"] = _div(g.gross_profit, g.revenue)
        r["operating_margin"] = _div(g.ebit, g.revenue)
        r["net_margin"] = _div(g.net_income, g.revenue)
        r["roa"] = _div(g.net_income, _avg(g, "total_assets"))
        r["roe"] = _div(g.net_income, _avg(g, "equity"))
        # Leverage
        r["debt_to_equity"] = _div(g.total_debt, g.equity)
        net_debt = g.total_debt - g.cash.fillna(0) - g.short_term_investments.fillna(0)
        r["net_debt"] = net_debt
        r["net_debt_to_ebitda"] = _div(net_debt, g.ebitda)
        r["interest_coverage"] = _div(g.ebit, g.interest_expense)
        # Efficiency
        r["asset_turnover"] = _div(g.revenue, _avg(g, "total_assets"))
        r["receivables_turnover"] = _div(g.revenue, _avg(g, "receivables"))
        r["first_year_uses_closing_balance"] = g["fiscal_year"] == g["fiscal_year"].min()
        rows.append(r)
    return pd.concat(rows, ignore_index=True)


RATIO_NOTES = {
    "current_ratio": "Current assets / current liabilities. >1 means short-term obligations are covered.",
    "quick_ratio": "(Current assets - inventory) / current liabilities. Stricter: excludes stock that must be sold first.",
    "gross_margin": "Gross profit / revenue. Pricing power and production efficiency.",
    "operating_margin": "EBIT / revenue. Profit from core operations after operating costs.",
    "net_margin": "Net income / revenue. Bottom-line profit per dollar of sales.",
    "roa": "Net income / average total assets. How efficiently assets generate profit.",
    "roe": "Net income / average equity. Return to shareholders; inflated by leverage and buybacks (negative equity makes it meaningless).",
    "debt_to_equity": "Total debt / equity. Financial leverage.",
    "net_debt_to_ebitda": "(Debt - cash - short-term investments) / EBITDA. Years of EBITDA to repay net debt; negative = net cash.",
    "interest_coverage": "EBIT / interest expense. Times interest is covered by operating profit; <3x is a warning sign.",
    "asset_turnover": "Revenue / average total assets. Retailers are high, asset-heavy firms low.",
    "receivables_turnover": "Revenue / average receivables. How quickly customers pay.",
}
