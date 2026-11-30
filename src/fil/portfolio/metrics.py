"""Task 2.1: individual asset analysis. Every metric with its formula.

Notation: r_t = simple daily return, N = 252 trading days per year,
rf_t = daily risk-free rate (3-month T-bill / 252).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fil import config

N = config.TRADING_DAYS


def simple_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame:
    """r_t = P_t / P_{t-1} - 1, from Adjusted Close."""
    return prices.pct_change(fill_method=None).iloc[1:]


def period_returns(prices: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Weekly ('W-FRI') or monthly ('ME') returns from period-end prices."""
    return prices.resample(freq).last().pct_change(fill_method=None).iloc[1:]


def cumulative_returns(r: pd.DataFrame) -> pd.DataFrame:
    """Growth of 1 unit minus 1: prod(1 + r_t) - 1."""
    return (1 + r).cumprod() - 1


def annualised_return(r: pd.Series | pd.DataFrame):
    """Geometric (CAGR): (prod(1 + r_t))^(N / T) - 1."""
    r = r.dropna() if isinstance(r, pd.Series) else r
    growth = (1 + r).prod()
    return growth ** (N / r.count()) - 1


def annualised_volatility(r):
    """sigma_annual = sigma_daily * sqrt(N)."""
    return r.std() * np.sqrt(N)


def beta(r: pd.Series, market: pd.Series) -> float:
    """beta = Cov(r_i, r_m) / Var(r_m). >1 means more sensitive than the market."""
    df = pd.concat([r, market], axis=1).dropna()
    return df.cov().iloc[0, 1] / df.iloc[:, 1].var()


def drawdown(r: pd.Series) -> pd.Series:
    wealth = (1 + r.fillna(0)).cumprod()
    return wealth / wealth.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    """Largest peak-to-trough fall in cumulative wealth (a negative number)."""
    return drawdown(r).min()


def historical_var(r: pd.Series, level: float = 0.95) -> float:
    """1-day historical VaR as a positive loss: -quantile_{1-level}(r)."""
    return -np.nanquantile(r, 1 - level)


def sharpe_ratio(r: pd.Series, rf: pd.Series | float = 0.0) -> float:
    """(mean(r - rf) / std(r - rf)) * sqrt(N). Excess return per unit of total risk."""
    ex = (r - (rf.reindex(r.index).ffill() if isinstance(rf, pd.Series) else rf)).dropna()
    return ex.mean() / ex.std() * np.sqrt(N)


def sortino_ratio(r: pd.Series, rf: pd.Series | float = 0.0) -> float:
    """mean(excess) / downside deviation * sqrt(N). Only penalises bad volatility.
    Downside deviation = sqrt(mean(min(excess, 0)^2))."""
    ex = (r - (rf.reindex(r.index).ffill() if isinstance(rf, pd.Series) else rf)).dropna()
    dd = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    return ex.mean() / dd * np.sqrt(N) if dd > 0 else np.nan


def calmar_ratio(r: pd.Series) -> float:
    """Annualised return / |maximum drawdown|. Return per unit of worst pain."""
    mdd = max_drawdown(r)
    return annualised_return(r) / abs(mdd) if mdd < 0 else np.nan


def asset_summary(prices: pd.DataFrame, market: pd.Series, rf_daily: pd.Series) -> pd.DataFrame:
    """One row per asset with every Task 2.1 metric."""
    r = simple_returns(prices)
    m = simple_returns(market).reindex(r.index)
    weekly, monthly = period_returns(prices, "W-FRI"), period_returns(prices, "ME")
    rows = {}
    for t in prices.columns:
        x = r[t].dropna()
        rows[t] = {
            "mean_daily_return": x.mean(),
            "mean_weekly_return": weekly[t].mean(),
            "mean_monthly_return": monthly[t].mean(),
            "annualised_return": annualised_return(x),
            "cumulative_return": (1 + x).prod() - 1,
            "daily_volatility": x.std(),
            "annualised_volatility": annualised_volatility(x),
            "beta": beta(x, m),
            "max_drawdown": max_drawdown(x),
            "hist_var_95_1d": historical_var(x, 0.95),
            "hist_var_99_1d": historical_var(x, 0.99),
            "sharpe": sharpe_ratio(x, rf_daily),
            "sortino": sortino_ratio(x, rf_daily),
            "calmar": calmar_ratio(x),
        }
    return pd.DataFrame(rows).T


METRIC_GLOSSARY = {
    "annualised_return": ("(prod(1+r))^(252/T) - 1", "Compound growth rate per year."),
    "cumulative_return": ("prod(1+r) - 1", "Total gain over the whole sample."),
    "annualised_volatility": ("std(r) * sqrt(252)", "Typical yearly swing; the standard risk measure."),
    "beta": ("Cov(r_i, r_m) / Var(r_m)", "Sensitivity to the S&P 500. 1.5 = moves 1.5% when the market moves 1%."),
    "max_drawdown": ("min(W_t / max_{s<=t} W_s - 1)", "Worst peak-to-trough loss an investor would have lived through."),
    "hist_var_95_1d": ("-5th percentile of daily returns", "On 95% of days the loss was smaller than this."),
    "sharpe": ("mean(r - rf) / std(r - rf) * sqrt(252)", "Excess return per unit of total risk. >1 is strong."),
    "sortino": ("mean(r - rf) / downside dev * sqrt(252)", "Like Sharpe, but only counts downside volatility."),
    "calmar": ("annual return / |max drawdown|", "Return earned per unit of worst-case loss."),
}
