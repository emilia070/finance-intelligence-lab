"""Tasks 3.2 and 3.3: momentum and mean-reversion signals.

All signals at date t use prices up to and including t only. The backtester
executes them one day later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ----------------------------------------------------------------- momentum
def momentum(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    """n-day momentum: P_t / P_{t-n} - 1."""
    return prices / prices.shift(window) - 1


def relative_strength(prices: pd.DataFrame, benchmark: pd.Series, window: int = 50) -> pd.DataFrame:
    """Stock momentum minus benchmark momentum over the same window (>0 = outperforming)."""
    bm = benchmark / benchmark.shift(window) - 1
    return momentum(prices, window).sub(bm, axis=0)


def momentum_features(prices: pd.DataFrame, benchmark: pd.Series) -> dict[str, pd.DataFrame]:
    return {"mom_20": momentum(prices, 20), "mom_50": momentum(prices, 50),
            "mom_100": momentum(prices, 100), "rel_strength_50": relative_strength(prices, benchmark, 50)}


def ma_crossover_state(prices: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.DataFrame:
    """1 when the fast MA is above the slow MA (enter long), 0 otherwise (exit).
    NaN until the slow MA has enough history."""
    f, s = prices.rolling(fast).mean(), prices.rolling(slow).mean()
    state = (f > s).astype(float)
    return state.where(s.notna())


def momentum_weights(prices: pd.DataFrame, fast: int = 50, slow: int = 200,
                     abs_mom_window: int | None = None) -> pd.DataFrame:
    """Momentum strategy: hold, in equal weight, every stock in an uptrend.

    Entry: MA(fast) > MA(slow) [and, optionally, positive n-day momentum].
    Exit:  MA(fast) <= MA(slow).
    Uninvested capital stays in cash. Each stock's weight = 1/N of the universe,
    so the strategy is fully invested only when every stock is trending up.
    """
    state = ma_crossover_state(prices, fast, slow).fillna(0)
    if abs_mom_window:
        state = state * (momentum(prices, abs_mom_window) > 0)
    return state / prices.shape[1]


# ----------------------------------------------------------------- mean reversion
def zscore(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Z_t = (P_t - mu_t) / sigma_t with rolling mean and standard deviation."""
    mu = prices.rolling(window).mean()
    sd = prices.rolling(window).std()
    return (prices - mu) / sd


def mean_reversion_weights(prices: pd.DataFrame, window: int = 20, entry_z: float = -2.0,
                           exit_z: float = 0.0, stop_loss: float = 0.10,
                           max_holding: int = 20) -> pd.DataFrame:
    """Long-only mean reversion, evaluated per stock with an explicit state machine.

    Entry: Z_t < entry_z (price unusually far below its rolling mean).
    Exit when ANY of:
      * Z_t >= exit_z (price reverted towards the mean)
      * price fell more than `stop_loss` below the entry price (stop-loss)
      * position held for `max_holding` days (time stop: the reversion did not happen)
    Each open position gets 1/N weight.
    """
    z = zscore(prices, window)
    n = prices.shape[1]
    out = np.zeros(prices.shape)
    P, Z = prices.values, z.values
    for j in range(n):
        in_pos, entry_px, held = False, 0.0, 0
        for i in range(len(prices)):
            if np.isnan(Z[i, j]):
                continue
            if in_pos:
                held += 1
                if Z[i, j] >= exit_z or P[i, j] < entry_px * (1 - stop_loss) or held >= max_holding:
                    in_pos = False
            elif Z[i, j] < entry_z:
                in_pos, entry_px, held = True, P[i, j], 0
            out[i, j] = 1.0 / n if in_pos else 0.0
    return pd.DataFrame(out, index=prices.index, columns=prices.columns)


def buy_and_hold_weights(prices: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight constant targets (the backtester rebalances only on large drift)."""
    return pd.DataFrame(1.0 / prices.shape[1], index=prices.index, columns=prices.columns)
