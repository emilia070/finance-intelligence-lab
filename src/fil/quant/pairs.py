"""Task 3.4: statistical arbitrage with cointegrated pairs.

Correlation is NOT cointegration. Two trending stocks can be highly correlated
in returns while their price spread wanders off forever. Cointegration means a
linear combination of the (log) prices is stationary, i.e. the spread keeps
returning to a mean. That is what a pairs trade needs.

Procedure (Engle-Granger two-step), estimated on a FORMATION period only:
  1. Correlation of daily returns (descriptive only).
  2. Stationarity of each log price (ADF test): prices should be non-stationary, I(1).
  3. OLS hedge ratio: log(A) = alpha + beta * log(B) + e.
  4. Spread e_t; ADF test on the spread (stationary => cointegrated).
     statsmodels' coint() is also reported because it uses the correct critical values.
  5. Z-score of the spread using formation-period mean and std.
  6. Signals in the TRADING period:
        z > +entry: short the spread (short A, long beta*B)
        z < -entry: long the spread  (long A, short beta*B)
        |z| < exit: close;  |z| > stop: stop-loss close.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint
import statsmodels.api as sm

warnings.filterwarnings("ignore", message="adfuller currently returns")


def analyse_pair(prices: pd.DataFrame, a: str, b: str) -> dict:
    la, lb = np.log(prices[a]), np.log(prices[b])
    df = pd.concat([la, lb], axis=1).dropna()
    la, lb = df[a], df[b]
    ret_corr = la.diff().corr(lb.diff())
    X = sm.add_constant(lb)
    ols = sm.OLS(la, X).fit()
    alpha, beta = ols.params.iloc[0], ols.params.iloc[1]
    spread = la - alpha - beta * lb
    adf_spread = adfuller(spread, autolag="AIC")
    eg_t, eg_p, _ = coint(la, lb)
    # half-life of mean reversion from an AR(1) on the spread
    lag = spread.shift(1).dropna()
    d = spread.diff().dropna()
    phi = sm.OLS(d, sm.add_constant(lag)).fit().params.iloc[1]
    half_life = -np.log(2) / phi if phi < 0 else np.inf
    return {
        "pair": f"{a}/{b}", "a": a, "b": b, "return_correlation": ret_corr,
        "adf_p_log_a": adfuller(la, autolag="AIC")[1], "adf_p_log_b": adfuller(lb, autolag="AIC")[1],
        "hedge_ratio": beta, "alpha": alpha, "adf_stat_spread": adf_spread[0],
        "adf_p_spread": adf_spread[1], "engle_granger_p": eg_p,
        "spread_mean": spread.mean(), "spread_std": spread.std(), "half_life_days": half_life,
        "cointegrated_5pct": eg_p < 0.05,
    }


def pair_signals(prices: pd.DataFrame, stats: dict, entry: float = 2.0, exit: float = 0.5,
                 stop: float = 4.0, gross: float = 1.0) -> tuple[pd.DataFrame, pd.Series]:
    """Target weights for A and B (dollar amounts proportional to 1 and beta)."""
    a, b, beta = stats["a"], stats["b"], stats["hedge_ratio"]
    spread = np.log(prices[a]) - stats["alpha"] - beta * np.log(prices[b])
    z = (spread - stats["spread_mean"]) / stats["spread_std"]
    pos = np.zeros(len(z))
    state, blocked = 0, False   # blocked: after a stop-loss, wait for |z| < entry before re-entering
    for i, zi in enumerate(z.values):
        if np.isnan(zi):
            pos[i] = state
            continue
        if blocked and abs(zi) < entry:
            blocked = False
        if state == 0 and not blocked:
            if entry < zi < stop:
                state = -1
            elif -stop < zi < -entry:
                state = 1
        elif state != 0 and abs(zi) > stop:
            state, blocked = 0, True
        elif state != 0 and abs(zi) < exit:
            state = 0
        pos[i] = state
    scale = gross / (1 + abs(beta))
    w = pd.DataFrame({a: pos * scale, b: -pos * beta * scale}, index=prices.index)
    return w, z
