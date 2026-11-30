"""Task 3.5: machine-learning models for the 5-day return direction.

Design choices that prevent the classic mistakes:
  * Target: 1 if the return from close t to close t+5 is positive, else 0.
  * Features use information up to close t only.
  * Chronological split: training/tuning data end before HOLDOUT_START; the
    holdout is never used for model or hyperparameter selection.
  * Because the 5-day target overlaps, a 5-day PURGE gap separates training
    and validation folds (otherwise labels leak across the boundary).
  * Hyperparameters are tuned with expanding-window time-series CV on training data.
  * Out-of-sample predictions are produced with an EXPANDING WINDOW: the
    selected model is re-fitted every quarter on all data available up to then.
  * Standardisation is inside the pipeline, so it is fitted on training data only.
"""
from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)
HORIZON = 5


def build_dataset(prices: pd.DataFrame, volume: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """Long panel: one row per (date, ticker) with features and the target."""
    r1 = prices.pct_change(fill_method=None)
    mret = market.pct_change(fill_method=None)
    feats = {
        "ret_1d": r1,
        "ret_5d": prices.pct_change(5, fill_method=None),
        "ret_20d": prices.pct_change(20, fill_method=None),
        "mom_50": prices.pct_change(50, fill_method=None),
        "mom_100": prices.pct_change(100, fill_method=None),
        "vol_20": r1.rolling(20).std(),
        "vol_ratio_20_100": r1.rolling(20).std() / r1.rolling(100).std(),
        "volume_z_20": (volume - volume.rolling(20).mean()) / volume.rolling(20).std(),
        "px_to_ma50": prices / prices.rolling(50).mean() - 1,
        "ma50_to_ma200": prices.rolling(50).mean() / prices.rolling(200).mean() - 1,
    }
    panel = pd.concat({k: v.stack() for k, v in feats.items()}, axis=1)
    panel.index.names = ["date", "ticker"]
    mk = pd.DataFrame({"mkt_ret_5d": market.pct_change(5, fill_method=None),
                       "mkt_vol_20": mret.rolling(20).std()})
    panel = panel.join(mk, on="date")
    fwd = (prices.shift(-HORIZON) / prices - 1).stack()
    fwd.index.names = ["date", "ticker"]
    panel["fwd_ret_5d"] = fwd
    panel["target"] = (panel["fwd_ret_5d"] > 0).astype(float).where(panel["fwd_ret_5d"].notna())
    return panel.replace([np.inf, -np.inf], np.nan).dropna(subset=[c for c in panel.columns if c != "fwd_ret_5d" and c != "target"])


FEATURES = ["ret_1d", "ret_5d", "ret_20d", "mom_50", "mom_100", "vol_20", "vol_ratio_20_100",
            "volume_z_20", "px_to_ma50", "ma50_to_ma200", "mkt_ret_5d", "mkt_vol_20"]


def _xgb_or_fallback(**params):
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(eval_metric="logloss", n_jobs=-1, verbosity=0, **params), "XGBoost"
    except ImportError:  # pragma: no cover
        from sklearn.ensemble import HistGradientBoostingClassifier

        log.warning("xgboost not installed: using sklearn HistGradientBoosting instead")
        mapped = {"max_iter": params.get("n_estimators", 200), "max_depth": params.get("max_depth", 3),
                  "learning_rate": params.get("learning_rate", 0.05)}
        return HistGradientBoostingClassifier(**mapped), "HistGradientBoosting (xgboost fallback)"


MODEL_GRIDS = {
    "logistic_regression": {"C": [0.01, 0.1, 1.0]},
    "random_forest": {"n_estimators": [300], "max_depth": [3, 6], "min_samples_leaf": [200, 1000]},
    "xgboost": {"n_estimators": [200], "max_depth": [2, 4], "learning_rate": [0.03, 0.1],
                "subsample": [0.8], "colsample_bytree": [0.8]},
}


def make_model(name: str, params: dict):
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params))
    if name == "random_forest":
        return RandomForestClassifier(n_jobs=-1, random_state=0, **params)
    if name == "xgboost":
        return _xgb_or_fallback(random_state=0, **params)[0]
    raise ValueError(name)


def time_folds(dates: pd.DatetimeIndex, n_splits: int = 4, purge: int = HORIZON):
    """Expanding-window folds over unique dates with a purge gap."""
    ud = np.array(sorted(dates.unique()))
    fold = len(ud) // (n_splits + 1)
    for k in range(1, n_splits + 1):
        train_end = ud[fold * k - 1]
        val_start_i = fold * k + purge
        val_end_i = min(fold * (k + 1), len(ud)) - 1
        if val_start_i >= val_end_i:
            continue
        yield train_end, ud[val_start_i], ud[val_end_i]


def tune(name: str, train: pd.DataFrame) -> tuple[dict, float]:
    """Grid search with purged expanding-window CV; returns best params and mean AUC."""
    dates = train.index.get_level_values("date")
    grid = MODEL_GRIDS[name]
    keys = list(grid)
    best, best_auc = None, -np.inf
    for combo in itertools.product(*[grid[k] for k in keys]):
        params = dict(zip(keys, combo))
        aucs = []
        for tr_end, va_start, va_end in time_folds(pd.DatetimeIndex(dates)):
            tr = train[dates <= tr_end]
            va = train[(dates >= va_start) & (dates <= va_end)]
            m = make_model(name, params).fit(tr[FEATURES], tr["target"])
            aucs.append(roc_auc_score(va["target"], m.predict_proba(va[FEATURES])[:, 1]))
        if np.mean(aucs) > best_auc:
            best, best_auc = params, float(np.mean(aucs))
    return best, best_auc


def expanding_predictions(name: str, params: dict, data: pd.DataFrame, holdout_start: str,
                          refit_freq: str = "Q") -> pd.Series:
    """Out-of-sample probabilities for the holdout, re-fitting every quarter on all
    data whose 5-day target was already known (purged) at refit time."""
    dates = data.index.get_level_values("date")
    hold = data[dates >= holdout_start]
    hdates = hold.index.get_level_values("date")
    periods = hdates.to_period(refit_freq)
    preds = []
    ud_all = np.array(sorted(dates.unique()))
    for p in periods.unique():
        block = hold[periods == p]
        first = block.index.get_level_values("date").min()
        i = np.searchsorted(ud_all, first)
        cutoff = ud_all[max(0, i - HORIZON - 1)]   # last date whose target is fully observed
        tr = data[(dates <= cutoff)].dropna(subset=["target"])
        m = make_model(name, params).fit(tr[FEATURES], tr["target"])
        preds.append(pd.Series(m.predict_proba(block[FEATURES])[:, 1], index=block.index))
    return pd.concat(preds)


def classification_report(y: pd.Series, p: pd.Series, threshold: float = 0.5) -> dict:
    yhat = (p >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0), "f1": f1_score(y, yhat, zero_division=0),
            "roc_auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "base_rate_up": float(y.mean()), "n_obs": int(len(y))}


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted": mean_pred, "fraction_positive": frac_pos})


def probability_to_weights(proba: pd.Series, top_k: int = 5, min_prob: float = 0.5,
                           rebalance_every: int = 5) -> pd.DataFrame:
    """Trading rule: every 5 days, hold (equal weight) the top_k stocks with the highest
    predicted probability of rising, provided that probability exceeds min_prob."""
    wide = proba.unstack("ticker").sort_index()
    w = pd.DataFrame(0.0, index=wide.index, columns=wide.columns)
    for i, d in enumerate(wide.index):
        if i % rebalance_every:
            w.iloc[i] = w.iloc[i - 1]
            continue
        row = wide.loc[d].dropna()
        picks = row[row > min_prob].nlargest(top_k).index
        if len(picks):
            w.loc[d, picks] = 1.0 / top_k
    return w
