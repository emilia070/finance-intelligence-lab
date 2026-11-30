"""Task 4.3: credit risk models.

Three clearly separated parts, so real and illustrative results are never mixed:

A) LABELLED PD MODEL (real default labels).
   None of our 10 mega-cap companies has defaulted, so their own history contains
   no default labels. Instead the logistic regression is trained on a public,
   genuinely labelled dataset: the "Taiwanese Bankruptcy Prediction" dataset
   (UCI Machine Learning Repository, id 572, CC BY 4.0; Taiwan Economic Journal
   1999-2009, label = bankrupt under Taiwan Stock Exchange rules).
   Its features are pre-normalised ratios, so the fitted model is NOT applied to
   the US companies: it demonstrates PD modelling and validation on real labels.

B) MARKET-IMPLIED PD (Merton / Bharath-Shumway "naive" distance to default).
   A structural model that needs no default labels: equity is a call option on
   firm assets, default happens if asset value falls below debt.
     E = market cap, F = total debt (face value proxy), sigma_E = equity vol,
     sigma_D = 0.05 + 0.25 sigma_E,  V = E + F,
     sigma_V = (E/V) sigma_E + (F/V) sigma_D,  mu = trailing 1-year stock return,
     DD = [ln(V/F) + (mu - 0.5 sigma_V^2) T] / (sigma_V sqrt(T)),  PD = N(-DD).
   Reference: Bharath & Shumway (2008), Review of Financial Studies.

C) ILLUSTRATIVE SCORECARD (no labels, expert weights).
   A transparent points system on financial ratios. It ranks relative credit
   quality but its weights are judgemental, NOT estimated from defaults, and it
   must be described as illustrative.
"""
from __future__ import annotations

import io
import logging
import zipfile

import numpy as np
import pandas as pd
import requests
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fil import config

log = logging.getLogger(__name__)

# ======================================================================= A
UCI_URL = "https://archive.ics.uci.edu/static/public/572/taiwanese+bankruptcy+prediction.zip"
CREDIT_DIR = config.DATA_RAW / "credit"
PREFERRED_FEATURES = [
    "roa(a) before interest and % after tax", "operating gross margin", "current ratio",
    "quick ratio", "debt ratio %", "interest coverage ratio (interest expense to ebit)",
    "total asset turnover", "cash flow to total assets", "net income to total assets",
    "net worth/assets", "operating profit rate", "cash/total assets",
]


def load_taiwan_bankruptcy() -> pd.DataFrame:
    """Download (once) and load the labelled dataset. If the download is blocked,
    place the dataset's data.csv in data/raw/credit/ manually."""
    CREDIT_DIR.mkdir(parents=True, exist_ok=True)
    path = CREDIT_DIR / "data.csv"
    if not path.exists():
        resp = requests.get(UCI_URL, timeout=60)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            path.write_bytes(z.read(name))
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def select_features(df: pd.DataFrame) -> list[str]:
    lower = {c.lower(): c for c in df.columns}
    found = [lower[f] for f in PREFERRED_FEATURES if f in lower]
    if len(found) < 5:  # column names changed: fall back to every numeric feature
        found = [c for c in df.columns if c != "Bankrupt?" and pd.api.types.is_numeric_dtype(df[c])]
    return found


def fit_pd_model(df: pd.DataFrame, seed: int = 42) -> dict:
    """Logistic regression PD = P(default=1 | X), validated on a stratified 30% test set.
    No resampling or class weights are used so that predicted PDs stay calibrated
    to the real ~3% default rate."""
    target = "Bankrupt?"
    feats = select_features(df)
    X, y = df[feats].astype(float), df[target].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1, 10]}, scoring="roc_auc",
                      cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    gs.fit(X_tr, y_tr)
    model = gs.best_estimator_
    p_tr, p_te = model.predict_proba(X_tr)[:, 1], model.predict_proba(X_te)[:, 1]
    # decision threshold chosen on TRAINING data (max F1), then applied to test data
    prec, rec, thr = precision_recall_curve(y_tr, p_tr)
    f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    threshold = float(thr[np.nanargmax(f1s)])
    metrics = {}
    for name, t in (("threshold_0.5", 0.5), ("threshold_maxF1_train", threshold)):
        yhat = (p_te >= t).astype(int)
        metrics[name] = {"threshold": t, "precision": precision_score(y_te, yhat, zero_division=0),
                         "recall": recall_score(y_te, yhat, zero_division=0),
                         "f1": f1_score(y_te, yhat, zero_division=0)}
    frac, mean_pred = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile")
    coefs = pd.Series(model[-1].coef_[0], index=feats).sort_values()
    return {"model": model, "features": feats, "best_C": gs.best_params_["logisticregression__C"],
            "cv_auc": gs.best_score_, "test_auc": roc_auc_score(y_te, p_te),
            "test_brier": brier_score_loss(y_te, p_te),
            "brier_naive": brier_score_loss(y_te, np.full(len(y_te), y_tr.mean())),
            "default_rate": float(y.mean()), "n_obs": len(y), "threshold_metrics": metrics,
            "calibration": pd.DataFrame({"mean_predicted_pd": mean_pred, "observed_default_rate": frac}),
            "coefficients": coefs}


# ======================================================================= B
def merton_naive_pd(equity_value: float, debt: float, sigma_e: float, mu: float, T: float = 1.0) -> dict:
    if not (equity_value > 0 and debt > 0 and sigma_e > 0):
        return {"distance_to_default": np.nan, "pd_merton": np.nan}
    sigma_d = 0.05 + 0.25 * sigma_e
    V = equity_value + debt
    sigma_v = equity_value / V * sigma_e + debt / V * sigma_d
    dd = (np.log(V / debt) + (mu - 0.5 * sigma_v ** 2) * T) / (sigma_v * np.sqrt(T))
    return {"distance_to_default": float(dd), "pd_merton": float(stats.norm.cdf(-dd)),
            "asset_volatility": sigma_v}


def merton_table(fin: pd.DataFrame, prices: pd.DataFrame, tickers: list[str],
                 pd_floor: float = 0.0003) -> pd.DataFrame:
    """Market-implied PD at each company's latest fiscal year end.
    PD floor 0.03% follows the Basel IRB minimum PD for corporate exposures."""
    rows = []
    for t in tickers:
        f = fin[fin.ticker == t].sort_values("reporting_period")
        if f.empty or t not in prices:
            continue
        last = f.iloc[-1]
        px = prices[t].dropna()
        px = px[px.index <= last.reporting_period + pd.Timedelta(days=5)]
        if len(px) < 260 or pd.isna(last.get("diluted_shares")):
            continue
        r = px.pct_change().dropna().iloc[-252:]
        E = float(px.iloc[-1] * last.diluted_shares)
        res = merton_naive_pd(E, float(last.total_debt), float(r.std() * np.sqrt(252)),
                              float(px.iloc[-1] / px.iloc[-253] - 1))
        rows.append({"ticker": t, "as_of": last.reporting_period.date(), "market_cap": E,
                     "total_debt": last.total_debt, "equity_volatility": r.std() * np.sqrt(252),
                     **res, "pd_used": max(res["pd_merton"], pd_floor) if pd.notna(res["pd_merton"]) else np.nan})
    return pd.DataFrame(rows)


# ======================================================================= C
# Illustrative points per ratio band: (ratio, direction, [band edges], [points]).
# Higher score = stronger credit. Weights are expert judgement, NOT fitted.
SCORECARD = [
    ("interest_coverage", "higher_better", [3, 8, 20], [0, 10, 20, 25]),
    ("net_debt_to_ebitda", "lower_better", [0, 1.5, 3], [25, 20, 10, 0]),
    ("debt_to_equity", "lower_better", [0.5, 1.0, 2.0], [15, 10, 5, 0]),
    ("current_ratio", "higher_better", [0.8, 1.0, 1.5], [0, 5, 10, 15]),
    ("operating_margin", "higher_better", [0.05, 0.15, 0.25], [0, 5, 10, 10]),
    ("roa", "higher_better", [0.02, 0.06, 0.12], [0, 4, 8, 10]),
]
BANDS = [(80, "A: very strong"), (60, "B: strong"), (40, "C: adequate"), (20, "D: weak"), (-1, "E: vulnerable")]


def _points(value, edges, points):
    if pd.isna(value):
        return np.nan
    return points[int(np.searchsorted(edges, value, side="right"))]


def illustrative_scorecard(ratios: pd.DataFrame) -> pd.DataFrame:
    latest = ratios.sort_values("fiscal_year").groupby("ticker").tail(1).copy()
    total, max_avail = 0, 0
    for name, direction, edges, pts in SCORECARD:
        v = latest[name].copy()
        if name == "interest_coverage":
            v = v.where(v.notna(), np.inf)   # no interest expense reported = no burden
        latest[f"pts_{name}"] = [_points(x, edges, pts) for x in v]
        total = total + latest[f"pts_{name}"].fillna(0)
        max_avail = max_avail + latest[f"pts_{name}"].notna() * max(pts)
    latest["score"] = (total / max_avail * 100).round(1)   # rescaled if a ratio is missing
    latest["band"] = [next(lbl for cut, lbl in BANDS if s > cut) for s in latest["score"]]
    latest["label"] = "ILLUSTRATIVE (expert weights, not estimated from default data)"
    return latest
