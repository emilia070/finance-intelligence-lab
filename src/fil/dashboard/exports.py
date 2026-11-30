"""Module 05: export a star schema of processed CSVs for Power BI.

Dimensions : dim_date, dim_company, dim_strategy
Facts      : prices, portfolio values/weights, asset metrics, correlation, frontier,
             Monte Carlo, strategy equity/metrics, VaR, risk summary, financials,
             ratios, credit, ECL, stress tests
Also writes reconciliation.csv: headline numbers straight from the Python models,
so every Power BI card can be checked against them.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from fil import config
from fil.data import database as db

log = logging.getLogger(__name__)
P, X, T = config.DATA_PROCESSED, config.DATA_EXPORTS, config.TABLES

STRATEGIES = [
    ("equal_weight", "A: Equal weight", "M02 Portfolio", "portfolio"),
    ("min_variance", "B: Minimum variance", "M02 Portfolio", "portfolio"),
    ("max_sharpe", "C: Maximum Sharpe", "M02 Portfolio", "portfolio"),
    ("sp500", "S&P 500", "Benchmark", "benchmark"),
    ("momentum_ma50_200", "Momentum MA 50/200", "M03 Quant", "trading"),
    ("mean_reversion", "Mean reversion (z-score)", "M03 Quant", "trading"),
    ("pairs_stat_arb", "Pairs statistical arbitrage", "M03 Quant", "trading"),
    ("ml_logistic_regression", "ML: logistic regression", "M03 Quant", "trading"),
    ("ml_random_forest", "ML: random forest", "M03 Quant", "trading"),
    ("ml_xgboost", "ML: XGBoost", "M03 Quant", "trading"),
    ("bench_sp500_buy_hold", "S&P 500 buy-and-hold", "Benchmark", "benchmark"),
    ("bench_equal_weight_buy_hold", "Equal weight buy-and-hold", "Benchmark", "benchmark"),
    ("bench_equal_weight_rebalanced", "Equal weight rebalanced", "Benchmark", "benchmark"),
]


def _read(name: str, **kw) -> pd.DataFrame | None:
    for folder in (P, T):
        f = folder / name
        if f.exists():
            return pd.read_csv(f, **kw)
    log.warning("missing %s (run the earlier modules first)", name)
    return None


def _write(df: pd.DataFrame | None, name: str) -> None:
    if df is not None:
        df.to_csv(X / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        log.info("export %-28s %8d rows", name, len(df))


def export_all() -> None:
    eng = db.get_engine()
    comps = db.read_companies(eng)
    prices = db.read_prices_long(eng)
    prices = prices.sort_values(["ticker", "date"])
    prices["daily_return"] = prices.groupby("ticker")["adjusted_close"].pct_change()

    # ---- dimensions
    dates = pd.DataFrame({"date": pd.to_datetime(sorted(prices.date.unique()))})
    dates["year"], dates["quarter"] = dates.date.dt.year, "Q" + dates.date.dt.quarter.astype(str)
    dates["month"], dates["month_name"] = dates.date.dt.month, dates.date.dt.strftime("%b")
    dates["year_month"] = dates.date.dt.strftime("%Y-%m")
    dates["period"] = np.where(dates.date >= pd.Timestamp(config.HOLDOUT_START), "Holdout", "In-sample")
    _write(dates, "dim_date")
    _write(comps, "dim_company")
    _write(pd.DataFrame(STRATEGIES, columns=["strategy", "strategy_name", "module", "strategy_type"]), "dim_strategy")

    # ---- prices
    _write(prices[["date", "ticker", "open", "high", "low", "close", "adjusted_close", "volume",
                   "daily_return", "outlier_flag"]], "fact_prices")

    # ---- Module 02
    wf = _read("m02_walk_forward_returns.csv", parse_dates=[0])
    if wf is not None:
        wf = wf.rename(columns={wf.columns[0]: "date"}).melt("date", var_name="strategy", value_name="daily_return")
        wf = wf.sort_values(["strategy", "date"])
        wf["value_eur"] = config.INITIAL_CAPITAL * wf.groupby("strategy")["daily_return"].transform(lambda r: (1 + r).cumprod())
        wf["drawdown"] = wf.groupby("strategy")["value_eur"].transform(lambda v: v / v.cummax() - 1)
        rf = db.risk_free_daily(eng).rename("rf_daily")
        wf = wf.merge(rf, left_on="date", right_index=True, how="left")
        wf["rf_daily"] = wf.groupby("strategy")["rf_daily"].transform(lambda x: x.ffill().bfill())
        _write(wf, "fact_portfolio_daily")
    w = _read("m02_weights.csv")
    if w is not None:
        _write(w.melt("ticker", var_name="strategy", value_name="weight"), "fact_portfolio_weights")
    _write(_read("m02_walk_forward_weights.csv"), "fact_portfolio_weights_history")
    _write(_read("m02_asset_metrics.csv"), "fact_asset_metrics")
    corr = _read("m02_correlation.csv", index_col=0)
    if corr is not None:
        c = corr.stack().reset_index()
        c.columns = ["ticker_a", "ticker_b", "correlation"]
        _write(c, "fact_correlation")
    fr = _read("m02_efficient_frontier.csv")
    if fr is not None:
        _write(fr[["target_return", "expected_return", "volatility", "sharpe"]].reset_index(names="point"), "fact_frontier")
    _write(_read("m02_monte_carlo_summary.csv"), "fact_monte_carlo_summary")
    mc = _read("m02_monte_carlo_terminal_values.csv")
    if mc is not None:
        mc = mc.melt("simulation", var_name="key", value_name="terminal_value_eur")
        mc["distribution"] = np.where(mc.key.str.endswith("_t"), "t", "normal")
        mc["strategy"] = mc.key.str.replace(r"_(normal|t)$", "", regex=True)
        _write(mc.drop(columns="key"), "fact_monte_carlo_values")

    # ---- Module 03
    eq = _read("m03_equity_curves.csv", parse_dates=[0])
    if eq is not None:
        eq = eq.rename(columns={eq.columns[0]: "date"}).melt("date", var_name="strategy", value_name="equity_index").dropna()
        _write(eq, "fact_strategy_equity")
    _write(_read("m03_strategy_comparison.csv"), "fact_strategy_metrics")
    _write(_read("m03_regime_performance.csv"), "fact_strategy_regimes")
    _write(_read("m03_ml_holdout_metrics.csv"), "fact_ml_metrics")
    _write(_read("m03_pairs_cointegration_tests.csv"), "fact_pairs_tests")

    # ---- Module 04
    var = _read("m04_var_forecasts.csv", parse_dates=[0])
    if var is not None:
        _write(var.rename(columns={var.columns[0]: "date"}), "fact_var_daily")
    _write(_read("m04_var_backtest.csv"), "fact_var_backtest")
    rs = _read("m04_market_risk_summary.csv", index_col=0)
    if rs is not None:
        _write(rs.reset_index(names="strategy").melt("strategy", var_name="metric", value_name="value"), "fact_risk_summary")
    fin = db.read_financials(eng)
    _write(fin.drop(columns=["company_id"]), "fact_financials")
    _write(_read("m04_financial_ratios.csv"), "fact_ratios")
    merton, score, ecl = _read("m04_merton_pd.csv"), _read("m04_illustrative_scorecard.csv"), _read("m04_ecl_by_obligor.csv")
    if merton is not None and score is not None and ecl is not None:
        credit = merton.merge(score[["ticker", "score", "band", "label"]], on="ticker", how="left").merge(
            ecl.rename(columns={"obligor": "ticker"})[["ticker", "lgd", "ead", "ecl"]], on="ticker", how="left")
        _write(credit, "fact_credit")
    _write(_read("m04_stress_portfolio.csv"), "fact_stress_portfolio")
    _write(_read("m04_stress_corporate.csv"), "fact_stress_corporate")
    _write(_read("m04_stress_credit.csv"), "fact_stress_credit")

    reconciliation()


def reconciliation() -> None:
    """Headline figures computed in Python. Power BI cards must show the same values."""
    rows = []
    perf = _read("m02_performance_walk_forward.csv", index_col=0)
    if perf is not None:
        for s, r in perf.iterrows():
            for m in ("annualised_return", "annualised_volatility", "sharpe", "max_drawdown"):
                rows.append({"page": "Executive / Portfolio", "item": f"{s} {m} (walk-forward)", "python_value": r[m]})
    rs = _read("m04_market_risk_summary.csv", index_col=0)
    if rs is not None:
        for s, r in rs.iterrows():
            for m in ("hist_var_99", "hist_cvar_99", "annualised_volatility"):
                rows.append({"page": "Financial Risk", "item": f"{s} {m}", "python_value": r[m]})
    ecl = _read("m04_ecl_by_obligor.csv")
    if ecl is not None:
        rows.append({"page": "Financial Risk", "item": "portfolio total ECL (EUR)", "python_value": ecl.ecl.sum()})
    comp = _read("m03_strategy_comparison.csv")
    if comp is not None:
        for _, r in comp[comp.period == "holdout"].iterrows():
            rows.append({"page": "Quantitative Research", "item": f"{r.strategy} holdout sharpe", "python_value": r.sharpe})
    df = pd.DataFrame(rows)
    df["power_bi_value"] = ""
    df["matches"] = ""
    df.to_csv(X / "reconciliation.csv", index=False)
