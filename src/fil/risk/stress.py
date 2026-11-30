"""Task 4.5: scenario stress testing.

Scenarios (from the project plan):
                     Base   Adverse  Severe
  Equity market       0%     -15%     -30%
  Interest rates      3%      5%       7%
  Revenue growth      5%     -5%      -15%
  Operating expenses  0%     +10%     +20%

Transmission channels modelled
  1. Equity shock -> stock prices through each stock's market beta and its
     empirical sensitivity to changes in the 10-year Treasury yield
     (multi-factor regression on daily data).
  2. Volatility regime -> covariance: adverse/severe use covariance estimated
     on historical stress days (VIX 20-30 / VIX > 30), like Basel "stressed VaR".
  3. Revenue and cost shocks -> EBIT, EBITDA and cash flow of each company.
  4. Interest-rate shock -> interest expense on debt that reprices within the year.
  5. Weaker equity + higher volatility -> higher Merton PD -> higher expected credit loss.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from fil.risk.credit import merton_naive_pd


@dataclass(frozen=True)
class Scenario:
    name: str
    equity_return: float
    interest_rate: float
    revenue_growth: float
    opex_change: float
    vix_range: tuple[float, float] | None   # days used to estimate the stressed covariance


SCENARIOS = [
    Scenario("Base", 0.00, 0.03, 0.05, 0.00, None),
    Scenario("Adverse", -0.15, 0.05, -0.05, 0.10, (20, 30)),
    Scenario("Severe", -0.30, 0.07, -0.15, 0.20, (30, 1000)),
]
BASE_RATE = 0.03
TAX_RATE = 0.21               # US federal corporate tax rate
VARIABLE_COST_SHARE = 0.5     # assumption: half of operating costs scale with revenue
REPRICING_SHARE = 1.0         # assumption (conservative): all debt reprices within the horizon


def factor_betas(asset_returns: pd.DataFrame, market: pd.Series, d_rate_pp: pd.Series) -> pd.DataFrame:
    """r_i = a + b_mkt * r_m + b_rate * dY + e, with dY = daily change in 10y yield (pp)."""
    X = pd.concat([market.rename("mkt"), d_rate_pp.rename("rate")], axis=1)
    rows = {}
    for t in asset_returns:
        df = pd.concat([asset_returns[t], X], axis=1).dropna()
        fit = sm.OLS(df[t], sm.add_constant(df[["mkt", "rate"]])).fit()
        rows[t] = {"beta_market": fit.params["mkt"], "beta_rate_per_pp": fit.params["rate"],
                   "t_rate": fit.tvalues["rate"], "r2": fit.rsquared}
    return pd.DataFrame(rows).T


def stressed_covariance(asset_returns: pd.DataFrame, vix: pd.Series | None, rng_vix) -> pd.DataFrame:
    if rng_vix is None or vix is None:
        return asset_returns.cov()
    v = vix.reindex(asset_returns.index).ffill()
    sel = asset_returns[(v >= rng_vix[0]) & (v < rng_vix[1])]
    return sel.cov() if len(sel) > 60 else asset_returns.cov()


def portfolio_stress(weights: dict[str, pd.Series], asset_returns: pd.DataFrame, betas: pd.DataFrame,
                     vix: pd.Series | None, capital: float) -> pd.DataFrame:
    rows = []
    for sc in SCENARIOS:
        shock = betas["beta_market"] * sc.equity_return + betas["beta_rate_per_pp"] * (sc.interest_rate - BASE_RATE) * 100
        cov = stressed_covariance(asset_returns, vix, sc.vix_range)
        for name, w in weights.items():
            w = w.reindex(shock.index).fillna(0)
            ret = float(shock @ w)
            vol_d = float(np.sqrt(w @ cov.loc[w.index, w.index] @ w))
            rows.append({"scenario": sc.name, "strategy": name, "portfolio_return": ret,
                         "portfolio_pnl": ret * capital, "daily_volatility": vol_d,
                         "annualised_volatility": vol_d * np.sqrt(252),
                         "param_var_99_1d": -stats.norm.ppf(0.01) * vol_d,
                         "param_var_99_1d_eur": -stats.norm.ppf(0.01) * vol_d * capital})
    df = pd.DataFrame(rows)
    base = df[df.scenario == "Base"].set_index("strategy")
    df["vol_change_vs_base"] = df.apply(lambda r: r.annualised_volatility / base.at[r.strategy, "annualised_volatility"] - 1, axis=1)
    df["var_change_vs_base"] = df.apply(lambda r: r.param_var_99_1d / base.at[r.strategy, "param_var_99_1d"] - 1, axis=1)
    return df


def corporate_stress(fin_latest: pd.DataFrame) -> pd.DataFrame:
    """One-year forward projection of each company's P&L and cash flow per scenario."""
    rows = []
    for _, f in fin_latest.iterrows():
        costs = f.revenue - f.ebit                       # all operating costs incl. D&A
        da = f.depreciation_amortization if pd.notna(f.depreciation_amortization) else 0.0
        implied_rate = f.interest_expense / f.total_debt if f.total_debt and pd.notna(f.interest_expense) else BASE_RATE
        for sc in SCENARIOS:
            rev = f.revenue * (1 + sc.revenue_growth)
            cost = costs * (VARIABLE_COST_SHARE * (1 + sc.revenue_growth) + (1 - VARIABLE_COST_SHARE)) * (1 + sc.opex_change)
            ebit = rev - cost
            ebitda = ebit + da
            rate = implied_rate + REPRICING_SHARE * (sc.interest_rate - BASE_RATE)
            interest = max(rate, 0) * (f.total_debt if pd.notna(f.total_debt) else 0)
            ebt = ebit - interest
            tax = max(ebt, 0) * TAX_RATE
            capex = f.capital_expenditure if pd.notna(f.capital_expenditure) else 0.0
            fcf = ebitda - interest - tax - capex             # simplified, ignores working capital
            net_debt = (f.total_debt or 0) - (f.cash or 0) - (f.short_term_investments if pd.notna(f.short_term_investments) else 0)
            rows.append({"ticker": f.ticker, "scenario": sc.name, "revenue": rev, "ebit": ebit, "ebitda": ebitda,
                         "interest_expense": interest, "free_cash_flow_proxy": fcf,
                         "interest_coverage": ebit / interest if interest > 0 else np.inf,
                         "net_debt_to_ebitda": net_debt / ebitda if ebitda > 0 else np.inf,
                         "debt_sustainable": (interest <= 0 or ebit / interest >= 3) and (ebitda > 0 and net_debt / ebitda <= 3)})
    df = pd.DataFrame(rows)
    base = df[df.scenario == "Base"].set_index("ticker")
    df["fcf_change_vs_base"] = df.apply(lambda r: r.free_cash_flow_proxy - base.at[r.ticker, "free_cash_flow_proxy"], axis=1)
    return df


def credit_stress(merton: pd.DataFrame, betas: pd.DataFrame, vix: pd.Series | None, asset_returns: pd.DataFrame,
                  book: pd.DataFrame, pd_floor: float = 0.0003) -> pd.DataFrame:
    """Stressed PDs: equity value falls by beta x market shock, equity volatility is
    re-estimated on stress-period days; debt is unchanged."""
    rows = []
    base_vol = asset_returns.std() * np.sqrt(252)
    for sc in SCENARIOS:
        cov = stressed_covariance(asset_returns, vix, sc.vix_range)
        vol = pd.Series(np.sqrt(np.diag(cov)) * np.sqrt(252), index=cov.index)
        for _, m in merton.iterrows():
            t = m.ticker
            shock = betas.at[t, "beta_market"] * sc.equity_return if t in betas.index else sc.equity_return
            sig = m.equity_volatility * (vol.get(t, base_vol.get(t)) / base_vol.get(t, 1))
            res = merton_naive_pd(m.market_cap * (1 + shock), m.total_debt, sig, mu=sc.equity_return)
            p = max(res["pd_merton"], pd_floor) if pd.notna(res["pd_merton"]) else np.nan
            b = book[book.obligor == t]
            lgd, ead = (b.lgd.iloc[0], b.ead.iloc[0]) if len(b) else (np.nan, np.nan)
            rows.append({"scenario": sc.name, "ticker": t, "equity_shock": shock, "equity_vol": sig,
                         "distance_to_default": res["distance_to_default"], "pd": p,
                         "lgd": lgd, "ead": ead, "ecl": p * lgd * ead})
    return pd.DataFrame(rows)
