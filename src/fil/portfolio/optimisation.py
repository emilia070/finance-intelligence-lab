"""Tasks 2.3-2.5: portfolio construction, constraints and the efficient frontier.

Solver: SciPy SLSQP (sequential least squares), which handles the linear
equality (weights sum to 1), bounds (2%-15%) and linear inequality (sector
cap 35%) constraints directly.

Inputs are annualised: mu = mean daily return * 252, Sigma = daily covariance * 252.
Historical means are noisy estimators of future returns; the report discusses
this, and `estimate_inputs(shrink=True)` offers Ledoit-Wolf covariance shrinkage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fil import config


@dataclass
class Constraints:
    min_weight: float = config.MIN_WEIGHT
    max_weight: float = config.MAX_WEIGHT
    max_sector: float = config.MAX_SECTOR_WEIGHT
    long_only: bool = True


def estimate_inputs(returns: pd.DataFrame, shrink: bool = False) -> tuple[pd.Series, pd.DataFrame]:
    mu = returns.mean() * config.TRADING_DAYS
    if shrink:
        from sklearn.covariance import LedoitWolf

        lw = LedoitWolf().fit(returns.dropna().values)
        cov = pd.DataFrame(lw.covariance_, index=returns.columns, columns=returns.columns)
    else:
        cov = returns.cov()
    return mu, cov * config.TRADING_DAYS


def portfolio_stats(w: np.ndarray, mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0) -> dict:
    ret = float(w @ mu.values)
    vol = float(np.sqrt(w @ cov.values @ w))
    return {"expected_return": ret, "volatility": vol, "sharpe": (ret - rf) / vol}


def _scipy_constraints(tickers: list[str], sectors: dict[str, str], c: Constraints) -> list[dict]:
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    for s in sorted(set(sectors[t] for t in tickers)):
        mask = np.array([sectors[t] == s for t in tickers], dtype=float)
        cons.append({"type": "ineq", "fun": lambda w, m=mask: c.max_sector - m @ w})
    return cons


def _solve(objective, tickers, sectors, c: Constraints, extra=None, x0=None) -> np.ndarray:
    n = len(tickers)
    lo = c.min_weight if c.long_only else -c.max_weight
    bounds = [(lo, c.max_weight)] * n
    cons = _scipy_constraints(tickers, sectors, c) + (extra or [])
    starts = [np.full(n, 1 / n)] if x0 is None else [x0]
    rng = np.random.default_rng(0)
    starts += [project_feasible(rng.dirichlet(np.ones(n)), c) for _ in range(4)]
    best = None
    for s in starts:
        res = minimize(objective, s, method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": 1000, "ftol": 1e-12})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("Optimisation failed: constraints may be infeasible")
    w = np.clip(best.x, lo, c.max_weight)
    return w / w.sum()


def project_feasible(w: np.ndarray, c: Constraints) -> np.ndarray:
    """Crude projection into the weight bounds (used only for solver start points)."""
    for _ in range(50):
        w = np.clip(w, c.min_weight, c.max_weight)
        w = w / w.sum()
    return w


def equal_weight(tickers: list[str]) -> pd.Series:
    """Portfolio A: w_i = 1/N."""
    return pd.Series(1 / len(tickers), index=tickers, name="equal_weight")


def min_variance(cov: pd.DataFrame, sectors: dict[str, str], c: Constraints = Constraints()) -> pd.Series:
    """Portfolio B: min_w w' Sigma w subject to the constraints."""
    tickers = list(cov.columns)
    S = cov.values
    w = _solve(lambda w: w @ S @ w, tickers, sectors, c)
    return pd.Series(w, index=tickers, name="min_variance")


def max_sharpe(mu: pd.Series, cov: pd.DataFrame, rf: float, sectors: dict[str, str],
               c: Constraints = Constraints()) -> pd.Series:
    """Portfolio C: max_w (w'mu - rf) / sqrt(w' Sigma w) (minimise the negative)."""
    tickers = list(cov.columns)
    m, S = mu.values, cov.values
    w = _solve(lambda w: -(w @ m - rf) / np.sqrt(w @ S @ w), tickers, sectors, c)
    return pd.Series(w, index=tickers, name="max_sharpe")


def target_return_portfolio(mu, cov, target, sectors, c: Constraints = Constraints()) -> pd.Series:
    tickers = list(cov.columns)
    S, m = cov.values, mu.values
    extra = [{"type": "eq", "fun": lambda w: w @ m - target}]
    w = _solve(lambda w: w @ S @ w, tickers, sectors, c, extra=extra)
    return pd.Series(w, index=tickers)


def check_constraints(w: pd.Series, sectors: dict[str, str], c: Constraints = Constraints(),
                      tol: float = 1e-6) -> pd.DataFrame:
    """Task 2.4: explicit pass/fail table for every constraint."""
    sec_w = w.groupby(w.index.map(sectors)).sum()
    rows = [
        ("weights sum to 100%", w.sum(), abs(w.sum() - 1) < tol),
        ("long only (all >= 0)", w.min(), w.min() >= -tol),
        (f"max {c.max_weight:.0%} per stock", w.max(), w.max() <= c.max_weight + tol),
        (f"min {c.min_weight:.0%} per stock", w.min(), w.min() >= c.min_weight - tol),
        (f"max {c.max_sector:.0%} per sector", sec_w.max(), sec_w.max() <= c.max_sector + tol),
    ]
    return pd.DataFrame(rows, columns=["constraint", "value", "satisfied"])


def max_feasible_return(mu, sectors, c: Constraints = Constraints()) -> float:
    tickers = list(mu.index)
    w = _solve(lambda w: -(w @ mu.values), tickers, sectors, c)
    return float(w @ mu.values)


def efficient_frontier(mu, cov, sectors, n_points: int = 100, c: Constraints = Constraints()) -> pd.DataFrame:
    """Task 2.5: trace n_points constrained frontier portfolios from the
    minimum-variance return up to the maximum feasible return."""
    w_mv = min_variance(cov, sectors, c)
    r_min = float(w_mv @ mu)
    r_max = max_feasible_return(mu, sectors, c)
    rows = [{"target_return": r_min, **portfolio_stats(w_mv.values, mu, cov),
             **{f"w_{k}": v for k, v in w_mv.items()}}]
    for target in np.linspace(r_min, r_max, n_points)[1:]:
        try:
            w = target_return_portfolio(mu, cov, target, sectors, c)
        except RuntimeError:
            continue
        st = portfolio_stats(w.values, mu, cov)
        rows.append({"target_return": target, **st, **{f"w_{k}": v for k, v in w.items()}})
    return pd.DataFrame(rows)


def random_feasible_portfolios(mu, cov, sectors, n: int = 5000, c: Constraints = Constraints(),
                               seed: int = 42) -> pd.DataFrame:
    """Random portfolios that satisfy every constraint (rejection sampling).
    Shown as the cloud of achievable risk/return combinations."""
    rng = np.random.default_rng(seed)
    k = len(mu)
    tickers = list(mu.index)
    sec_idx = pd.Series([sectors[t] for t in tickers])
    out = []
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        w = c.min_weight + (1 - k * c.min_weight) * rng.dirichlet(np.full(k, 1.5))
        if w.max() > c.max_weight or pd.Series(w).groupby(sec_idx).sum().max() > c.max_sector:
            continue
        st = portfolio_stats(w, mu, cov)
        out.append(st)
    return pd.DataFrame(out)
