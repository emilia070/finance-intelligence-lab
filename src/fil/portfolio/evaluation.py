"""Completion criterion for Module 02: compare the three portfolios on identical
historical periods and assumptions.

Two views:
  1. In-sample (static): weights estimated on the full history and held. Shows
     what the optimiser "thinks", but flatters optimised portfolios (look-ahead).
  2. Walk-forward (out-of-sample): every quarter, re-estimate inputs on the trailing
     3 years only, re-optimise, rebalance with transaction costs, and hold until
     the next quarter. This is the honest comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fil import config
from fil.portfolio import metrics as M
from fil.portfolio import optimisation as O


def build_weights(name: str, window: pd.DataFrame, sectors: dict, rf_annual: float) -> pd.Series:
    if name == "equal_weight":
        return O.equal_weight(list(window.columns))
    mu, cov = O.estimate_inputs(window, shrink=True)
    if name == "min_variance":
        return O.min_variance(cov, sectors)
    if name == "max_sharpe":
        return O.max_sharpe(mu, cov, rf_annual, sectors)
    raise ValueError(name)


def walk_forward(returns: pd.DataFrame, sectors: dict, rf_daily: pd.Series,
                 lookback: int = 756, freq: str = "Q",
                 cost_bps: float = config.COMMISSION_BPS + config.SLIPPAGE_BPS,
                 strategies=("equal_weight", "min_variance", "max_sharpe")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (daily net returns per strategy, weights history)."""
    returns = returns.dropna()
    dates = returns.index
    period = dates.to_period(freq)
    rebal_idx = {i for i in range(lookback, len(dates)) if period[i] != period[i - 1]}
    out, weights_log = {}, []
    for name in strategies:
        w = None
        daily = pd.Series(np.nan, index=dates)
        for i in range(lookback, len(dates)):
            cost = 0.0
            if i in rebal_idx or w is None:
                window = returns.iloc[i - lookback:i]
                rf_a = float(rf_daily.reindex(window.index).ffill().fillna(0).iloc[-1] * config.TRADING_DAYS)
                target = build_weights(name, window, sectors, rf_a)
                turnover = (target - (w if w is not None else 0)).abs().sum() if w is not None else 1.0
                cost = turnover * cost_bps / 1e4
                w = target
                weights_log.append(pd.DataFrame({"as_of_date": dates[i], "strategy": name,
                                                 "ticker": w.index, "weight": w.values}))
            r = returns.iloc[i]
            port_r = float(w @ r) - cost
            daily.iloc[i] = port_r
            w = w * (1 + r) / (1 + float(w @ r))   # drift between rebalances
        out[name] = daily
    return pd.DataFrame(out).dropna(), pd.concat(weights_log, ignore_index=True)


def static_backtest(returns: pd.DataFrame, weights: dict[str, pd.Series]) -> pd.DataFrame:
    """Buy-and-hold from the start with the given weights (no rebalancing)."""
    out = {}
    growth = (1 + returns.fillna(0)).cumprod()
    for name, w in weights.items():
        value = (growth[w.index] * w).sum(axis=1)
        out[name] = value.pct_change().fillna(value.iloc[0] - 1)
    return pd.DataFrame(out)


def performance_table(port_returns: pd.DataFrame, market: pd.Series, rf_daily: pd.Series) -> pd.DataFrame:
    rows = {}
    for c in port_returns.columns:
        r = port_returns[c].dropna()
        rows[c] = {
            "start": r.index.min().date(), "end": r.index.max().date(),
            "annualised_return": M.annualised_return(r),
            "annualised_volatility": M.annualised_volatility(r),
            "sharpe": M.sharpe_ratio(r, rf_daily), "sortino": M.sortino_ratio(r, rf_daily),
            "max_drawdown": M.max_drawdown(r), "calmar": M.calmar_ratio(r),
            "beta": M.beta(r, market.reindex(r.index)),
            "hist_var_95_1d": M.historical_var(r, 0.95),
            "cumulative_return": (1 + r).prod() - 1,
        }
    return pd.DataFrame(rows).T
