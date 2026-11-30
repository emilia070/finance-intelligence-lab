"""Task 2.6: Monte Carlo simulation of one-year portfolio outcomes.

Assumptions (also written into the report):
  * Daily asset returns ~ multivariate Normal(mu_d, Sigma_d) estimated from history,
    or multivariate Student-t (df=5) rescaled to the same covariance to add fat tails.
  * Returns are independent across days (no volatility clustering, no regime shifts).
  * Buy-and-hold for one year: weights drift with prices, no rebalancing, no costs.
  * Starting capital EUR 100m. Prices are in USD; the simulation assumes a fully
    currency-hedged investor, so FX risk is excluded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fil import config


def simulate_terminal_values(weights: pd.Series, mu_daily: pd.Series, cov_daily: pd.DataFrame,
                             n_sims: int = 10_000, horizon: int = config.TRADING_DAYS,
                             capital: float = config.INITIAL_CAPITAL, dist: str = "normal",
                             df: int = 5, seed: int = 2026, batch: int = 1000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tickers = list(weights.index)
    m = mu_daily[tickers].values
    L = np.linalg.cholesky(cov_daily.loc[tickers, tickers].values)
    alloc = weights.values * capital
    out = np.empty(n_sims)
    for start in range(0, n_sims, batch):
        b = min(batch, n_sims - start)
        z = rng.standard_normal((b, horizon, len(tickers)))
        if dist == "t":
            chi = rng.chisquare(df, (b, horizon, 1))
            z = z / np.sqrt(chi / df) * np.sqrt((df - 2) / df)  # unit variance t
        r = m + z @ L.T
        growth = np.prod(1 + r, axis=1)           # per-asset growth over the horizon
        out[start:start + b] = growth @ alloc
    return out


def summarise(values: np.ndarray, capital: float = config.INITIAL_CAPITAL) -> dict:
    ret = values / capital - 1
    return {
        "mean_terminal_value": values.mean(),
        "p05_terminal_value": np.percentile(values, 5),
        "median_terminal_value": np.median(values),
        "p95_terminal_value": np.percentile(values, 95),
        "prob_negative_return": (ret < 0).mean(),
        "prob_loss_over_10pct": (ret < -0.10).mean(),
        "expected_shortfall_5pct": capital - values[values <= np.percentile(values, 5)].mean(),
    }
