"""Task 4.1: market risk. VaR and CVaR are reported as POSITIVE loss fractions
of portfolio value over a one-day horizon.

  Historical VaR_a   = -quantile_{1-a}(r)
  Parametric VaR_a   = -(mu + z_{1-a} * sigma)              (normal assumption)
  Monte Carlo VaR_a  = -quantile_{1-a} of simulated portfolio returns from a
                        multivariate normal fitted to asset returns
  CVaR_a (Expected Shortfall) = -E[r | r <= -VaR_a]  (average loss beyond VaR)
Parametric CVaR (normal) = -(mu - sigma * phi(z_{1-a}) / (1-a)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from fil import config

N = config.TRADING_DAYS


def historical_var(r: pd.Series, a: float) -> float:
    return float(-np.nanquantile(r, 1 - a))


def historical_cvar(r: pd.Series, a: float) -> float:
    q = np.nanquantile(r, 1 - a)
    return float(-r[r <= q].mean())


def parametric_var(r: pd.Series, a: float) -> float:
    return float(-(r.mean() + stats.norm.ppf(1 - a) * r.std()))


def parametric_cvar(r: pd.Series, a: float) -> float:
    z = stats.norm.ppf(1 - a)
    return float(-(r.mean() - r.std() * stats.norm.pdf(z) / (1 - a)))


def monte_carlo_var(asset_returns: pd.DataFrame, w: pd.Series, a: float, n: int = 100_000,
                    seed: int = 11) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    R = asset_returns[w.index].dropna()
    sims = rng.multivariate_normal(R.mean().values, R.cov().values, size=n) @ w.values
    q = np.quantile(sims, 1 - a)
    return float(-q), float(-sims[sims <= q].mean())


def tracking_error(r: pd.Series, bench: pd.Series) -> float:
    """Annualised std of active returns (portfolio minus benchmark)."""
    return float((r - bench).dropna().std() * np.sqrt(N))


def risk_summary(asset_returns: pd.DataFrame, w: pd.Series, bench: pd.Series) -> dict:
    r = (asset_returns[w.index] @ w).dropna()
    b = bench.reindex(r.index)
    wealth = (1 + r).cumprod()
    out = {"daily_volatility": r.std(), "annualised_volatility": r.std() * np.sqrt(N),
           "beta": float(np.cov(r, b.fillna(0))[0, 1] / b.var()),
           "max_drawdown": float((wealth / wealth.cummax() - 1).min()),
           "tracking_error": tracking_error(r, b)}
    for a in (0.95, 0.99):
        tag = int(a * 100)
        mc_var, mc_cvar = monte_carlo_var(asset_returns, w, a)
        out.update({f"hist_var_{tag}": historical_var(r, a), f"param_var_{tag}": parametric_var(r, a),
                    f"mc_var_{tag}": mc_var, f"hist_cvar_{tag}": historical_cvar(r, a),
                    f"param_cvar_{tag}": parametric_cvar(r, a), f"mc_cvar_{tag}": mc_cvar})
    return out


# ------------------------------------------------------------------ VaR backtesting
def rolling_var_forecasts(r: pd.Series, a: float, window: int = 250) -> pd.DataFrame:
    """Out-of-sample VaR: each day's forecast uses only the previous `window` days."""
    hist = r.rolling(window).quantile(1 - a).shift(1).mul(-1)
    mu, sd = r.rolling(window).mean().shift(1), r.rolling(window).std().shift(1)
    param = -(mu + stats.norm.ppf(1 - a) * sd)
    df = pd.DataFrame({"return": r, "hist_var": hist, "param_var": param}).dropna()
    df["hist_exception"] = df["return"] < -df["hist_var"]
    df["param_exception"] = df["return"] < -df["param_var"]
    return df


def kupiec_pof(exceptions: pd.Series, a: float) -> dict:
    """Kupiec proportion-of-failures test. H0: exception rate = 1 - a.
    LR = -2 ln[(1-p)^(T-x) p^x] + 2 ln[(1-x/T)^(T-x) (x/T)^x] ~ chi2(1)."""
    T, x = len(exceptions), int(exceptions.sum())
    p = 1 - a
    phat = x / T if T else 0
    ll0 = (T - x) * np.log(1 - p) + x * np.log(p)
    ll1 = ((T - x) * np.log(1 - phat) if phat < 1 else 0) + (x * np.log(phat) if x > 0 else 0)
    lr = -2 * (ll0 - ll1)
    return {"observations": T, "exceptions": x, "expected": T * p, "exception_rate": phat,
            "kupiec_lr": lr, "kupiec_p": float(1 - stats.chi2.cdf(lr, 1))}


def christoffersen_independence(exceptions: pd.Series) -> dict:
    """Are exceptions clustered? H0: today's exception is independent of yesterday's."""
    e = exceptions.astype(int).values
    n00 = ((e[:-1] == 0) & (e[1:] == 0)).sum()
    n01 = ((e[:-1] == 0) & (e[1:] == 1)).sum()
    n10 = ((e[:-1] == 1) & (e[1:] == 0)).sum()
    n11 = ((e[:-1] == 1) & (e[1:] == 1)).sum()
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def ll(prob, k0, k1):
        return (k0 * np.log(1 - prob) if prob < 1 else 0) + (k1 * np.log(prob) if prob > 0 else 0)

    lr = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return {"christoffersen_lr": lr, "christoffersen_p": float(1 - stats.chi2.cdf(lr, 1))}


def basel_traffic_light(exceptions_250: int) -> str:
    """Basel zones for 99% VaR over 250 days: green 0-4, yellow 5-9, red 10+."""
    return "green" if exceptions_250 <= 4 else "yellow" if exceptions_250 <= 9 else "red"
