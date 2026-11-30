"""Module 03 pipeline: hypotheses tests, momentum, mean reversion, pairs,
machine learning, backtesting and strategy comparison.

Research protocol:
  * In-sample period  = start of data .. HOLDOUT_START - 1 day. Used for ALL
    parameter choices (thresholds, pairs, hyperparameters).
  * Holdout period    = HOLDOUT_START .. end. Touched once, for final evaluation.
Usage: python scripts/run_module03.py
"""
import logging

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from fil import config
from fil.data import database as db
from fil.plotting import NEUTRAL, SERIES, plt, save
from fil.quant import backtest as BT
from fil.quant import evaluation as EV
from fil.quant import ml as ML
from fil.quant import pairs as PR
from fil.quant import signals as SG

log = logging.getLogger("module03")
OUT, TAB = config.DATA_PROCESSED, config.TABLES
HOLD = pd.Timestamp(config.HOLDOUT_START)
COSTS = BT.BacktestConfig(initial_capital=1_000_000)
NO_COSTS = BT.BacktestConfig(initial_capital=1_000_000, commission_bps=0, slippage_bps=0)


def main() -> None:
    eng = db.get_engine()
    px_all = db.read_prices(eng)
    vol_all = db.read_prices(eng, field="volume")
    macro = db.read_macro(eng)
    tick = config.tickers()
    prices = px_all[tick].dropna()
    market = px_all[config.MARKET_BENCHMARK].reindex(prices.index).ffill()
    rf = db.risk_free_daily(eng).reindex(prices.index).ffill().bfill()
    start_eval = prices.index[200]                     # first day all 200-day signals exist
    ins_end = prices.index[prices.index < HOLD][-1]
    end = prices.index[-1]
    log.info("In-sample %s..%s | holdout %s..%s", start_eval.date(), ins_end.date(), HOLD.date(), end.date())
    periods = {"in_sample": (start_eval, ins_end), "holdout": (HOLD, end), "full": (start_eval, end)}

    results: dict[str, BT.BacktestResult] = {}

    # ---------------- 3.2 Momentum
    feats = SG.momentum_features(prices, market)
    pd.concat({k: v.stack() for k, v in feats.items()}, axis=1).to_csv(OUT / "m03_momentum_features.csv")
    w_mom = SG.momentum_weights(prices).loc[start_eval:]
    results["momentum_ma50_200"] = BT.run_backtest(prices, w_mom, COSTS)

    # per-stock: MA rule vs buy-and-hold (full period, with costs)
    rows = []
    for t in tick:
        p = prices[[t]]
        st = SG.ma_crossover_state(p).fillna(0).loc[start_eval:]
        r_rule = BT.run_backtest(p, st, COSTS)
        r_bh = BT.run_backtest(p, pd.DataFrame(1.0, index=st.index, columns=[t]), COSTS)
        a, b = BT.performance(r_rule, rf), BT.performance(r_bh, rf)
        rows.append({"ticker": t, "ma_rule_ann_return": a["annualised_return"], "ma_rule_sharpe": a["sharpe"],
                     "ma_rule_max_dd": a["max_drawdown"], "buy_hold_ann_return": b["annualised_return"],
                     "buy_hold_sharpe": b["sharpe"], "buy_hold_max_dd": b["max_drawdown"],
                     "ma_rule_trades": a["n_trades"]})
    per_stock = pd.DataFrame(rows)
    per_stock.to_csv(TAB / "m03_momentum_vs_buy_hold_by_stock.csv", index=False)

    # ---------------- 3.3 Mean reversion: choose parameters IN-SAMPLE only
    grid = []
    for window in (10, 20):
        for entry in (-1.5, -2.0, -2.5):
            for stop in (0.05, 0.10):
                w = SG.mean_reversion_weights(prices, window, entry, 0.0, stop).loc[start_eval:ins_end]
                res = BT.run_backtest(prices, w, COSTS)
                perf = BT.performance(res, rf)
                grid.append({"window": window, "entry_z": entry, "stop_loss": stop, **perf})
    grid = pd.DataFrame(grid)
    grid.to_csv(TAB / "m03_mean_reversion_grid_in_sample.csv", index=False)
    best = grid.sort_values("sharpe", ascending=False).iloc[0]
    log.info("Mean reversion chosen in-sample: window=%d entry=%.1f stop=%.2f", best.window, best.entry_z, best.stop_loss)
    w_mr = SG.mean_reversion_weights(prices, int(best.window), best.entry_z, 0.0, best.stop_loss).loc[start_eval:]
    results["mean_reversion"] = BT.run_backtest(prices, w_mr, COSTS)

    # ---------------- 3.4 Pairs: test on formation (in-sample), trade in holdout
    pair_px = px_all[sorted({x for p in config.CANDIDATE_PAIRS for x in p})].dropna()
    form = pair_px.loc[:ins_end]
    pair_stats = pd.DataFrame([PR.analyse_pair(form, a, b) for a, b in config.CANDIDATE_PAIRS])
    pair_stats.to_csv(TAB / "m03_pairs_cointegration_tests.csv", index=False)
    selected = pair_stats[pair_stats.cointegrated_5pct]
    pair_w = pd.DataFrame(0.0, index=pair_px.loc[HOLD:].index, columns=pair_px.columns)
    z_frames = {}
    for _, st in selected.iterrows():
        w, z = PR.pair_signals(pair_px.loc[HOLD:], st.to_dict(), gross=1.0 / max(len(selected), 1))
        pair_w[w.columns] += w
        z_frames[st.pair] = z
    if z_frames:
        pd.DataFrame(z_frames).to_csv(OUT / "m03_pairs_spread_z.csv")
    pairs_note = (f"{len(selected)} of {len(pair_stats)} candidate pairs passed the Engle-Granger test at 5% "
                  "on in-sample data and were traded in the holdout." if len(selected) else
                  "No candidate pair was cointegrated at 5% in-sample, so no pairs were traded: "
                  "a valid negative result for Hypothesis 3.")
    if len(selected):
        results["pairs_stat_arb"] = BT.run_backtest(pair_px, pair_w, BT.BacktestConfig(
            initial_capital=1_000_000, max_gross_exposure=1.0))

    # ---------------- 3.5 Machine learning
    data = ML.build_dataset(prices, vol_all[tick].reindex(prices.index), market)
    dates = data.index.get_level_values("date")
    purge_cut = prices.index[prices.index < HOLD][-ML.HORIZON - 1]
    train = data[dates <= purge_cut].dropna(subset=["target"])
    ml_rows, cal_frames, probas, tuned = [], [], {}, {}
    for name in ML.MODEL_GRIDS:
        params, cv_auc = ML.tune(name, train)
        tuned[name] = (params, cv_auc)
        log.info("%s tuned: %s (CV AUC %.3f)", name, params, cv_auc)
        p = ML.expanding_predictions(name, params, data, config.HOLDOUT_START)
        y = data.loc[p.index, "target"]
        ok = y.notna()
        rep = ML.classification_report(y[ok], p[ok])
        ml_rows.append({"model": name, "params": str(params), "cv_auc_in_sample": cv_auc, **rep})
        cal_frames.append(ML.calibration_table(y[ok], p[ok]).assign(model=name))
        probas[name] = p
    ml_table = pd.DataFrame(ml_rows)
    ml_table.to_csv(TAB / "m03_ml_holdout_metrics.csv", index=False)
    cal = pd.concat(cal_frames)
    cal.to_csv(TAB / "m03_ml_calibration.csv", index=False)
    pd.DataFrame(probas).to_csv(OUT / "m03_ml_holdout_probabilities.csv")
    best_model = max(tuned, key=lambda k: tuned[k][1])   # chosen on IN-SAMPLE CV, not holdout
    w_ml = ML.probability_to_weights(probas[best_model])
    results["ml_" + best_model] = BT.run_backtest(prices, w_ml, COSTS)
    res_ml_free = BT.run_backtest(prices, w_ml, NO_COSTS)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--", label="Perfect calibration")
    for (name, g), col in zip(cal.groupby("model", sort=False), SERIES):
        ax.plot(g.mean_predicted, g.fraction_positive, marker="o", ms=5, color=col, label=name)
    lo, hi = cal[["mean_predicted", "fraction_positive"]].min().min(), cal[["mean_predicted", "fraction_positive"]].max().max()
    ax.set_xlim(lo - 0.03, hi + 0.03)
    ax.set_ylim(lo - 0.03, hi + 0.03)
    ax.set_xlabel("Predicted probability of a positive 5-day return")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration on the holdout")
    ax.legend()
    save(fig, config.FIGURES / "m03_ml_calibration.png")

    # ---------------- Benchmarks (identical engine and costs)
    gspc = px_all[[config.MARKET_BENCHMARK]].reindex(prices.index).ffill()
    results["bench_sp500_buy_hold"] = BT.run_backtest(gspc, pd.DataFrame(1.0, index=prices.loc[start_eval:].index,
                                                                         columns=[config.MARKET_BENCHMARK]), COSTS)
    ew = SG.buy_and_hold_weights(prices).loc[start_eval:]
    results["bench_equal_weight_buy_hold"] = BT.run_backtest(
        prices, ew, BT.BacktestConfig(initial_capital=1_000_000, rebalance_threshold=1.0))
    results["bench_equal_weight_rebalanced"] = BT.run_backtest(prices, ew, COSTS)

    # ---------------- 3.6 / 3.7 Comparison
    rows = []
    for name, res in results.items():
        for per, (a, b) in periods.items():
            if res.equity.index[0] > a + pd.Timedelta(days=10):
                if per != "holdout":
                    continue     # pairs and ML only exist in the holdout
            perf = EV.segment_performance(res, a, b, rf)
            if perf:
                rows.append({"strategy": name, "period": per, **perf})
    comp = pd.DataFrame(rows)
    comp.to_csv(TAB / "m03_strategy_comparison.csv", index=False)

    hold_rets = pd.DataFrame({k: v.returns.loc[HOLD:] for k, v in results.items()})
    tests = pd.DataFrame({k: EV.hac_test(hold_rets[k], hold_rets["bench_equal_weight_buy_hold"])
                          for k in hold_rets.columns if not k.startswith("bench_equal_weight_buy")}).T
    tests.to_csv(TAB / "m03_holdout_significance_vs_equal_weight.csv")

    regimes = EV.market_regimes(market, macro.get("VIXCLS"))
    full_rets = pd.DataFrame({k: v.returns for k, v in results.items()}).loc[start_eval:]
    reg = EV.regime_table(full_rets, regimes, rf)
    reg.to_csv(TAB / "m03_regime_performance.csv", index=False)

    costs_effect = pd.DataFrame([
        {"variant": "with costs", **EV.segment_performance(results["ml_" + best_model], HOLD, end, rf)},
        {"variant": "zero costs", **EV.segment_performance(res_ml_free, HOLD, end, rf)}])
    costs_effect.to_csv(TAB / "m03_ml_cost_sensitivity.csv", index=False)

    # equity curves + transactions for Power BI
    eq = pd.DataFrame({k: v.equity / v.equity.iloc[0] for k, v in results.items()})
    eq.to_csv(OUT / "m03_equity_curves.csv")
    pd.concat([v.transactions.assign(strategy=k) for k, v in results.items()]).to_csv(
        OUT / "m03_transactions.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    hold_eq = eq.loc[HOLD:].dropna(axis=1, how="all")
    hold_eq = hold_eq / hold_eq.iloc[0]
    main_cols = [c for c in hold_eq.columns if not c.startswith("bench")]
    for c, col in zip(main_cols, SERIES):
        ax.plot(hold_eq[c], color=col, label=c)
    for c, ls in zip([c for c in hold_eq.columns if c.startswith("bench")], ["-", "--", ":"]):
        ax.plot(hold_eq[c], color=NEUTRAL, ls=ls, label=c)
    ax.set_title(f"Holdout period ({HOLD:%b %Y} onwards): growth of 1 after costs")
    ax.legend(fontsize=8, ncol=2)
    save(fig, config.FIGURES / "m03_holdout_equity.png")

    write_report(per_stock, grid, best, pair_stats, pairs_note, ml_table, best_model, comp, tests, reg,
                 costs_effect, periods)
    log.info("Module 03 complete. Report: reports/quant_research_report.md")


def write_report(per_stock, grid, best, pair_stats, pairs_note, ml, best_model, comp, tests, reg, costs, periods):
    fmt = lambda df: df.round(3).to_markdown(index=False)  # noqa: E731
    hold = comp[comp.period == "holdout"].drop(columns="period")
    lines = [
        "# Quantitative Research Report (Module 03)",
        "_Auto-generated by `scripts/run_module03.py`. Sections marked **[Your analysis]** are for your interpretation._\n",
        "## Protocol",
        f"* In-sample (all parameter and model choices): {periods['in_sample'][0]:%Y-%m-%d} to {periods['in_sample'][1]:%Y-%m-%d}",
        f"* Holdout (final evaluation only): {periods['holdout'][0]:%Y-%m-%d} to {periods['holdout'][1]:%Y-%m-%d}",
        f"* Costs: {config.COMMISSION_BPS:.0f} bps commission + {config.SLIPPAGE_BPS:.0f} bps slippage per trade; "
        "signals executed the day after they are generated.",
        "* Hypotheses and rejection criteria: `docs/research_hypotheses.md`.\n",
        "## H1 Momentum: MA(50) > MA(200) rule vs buy-and-hold, per stock (full period, after costs)",
        fmt(per_stock),
        f"\nThe rule beat buy-and-hold on Sharpe for {(per_stock.ma_rule_sharpe > per_stock.buy_hold_sharpe).sum()} "
        f"of {len(per_stock)} stocks and had a smaller drawdown for "
        f"{(per_stock.ma_rule_max_dd > per_stock.buy_hold_max_dd).sum()}. **[Your analysis]**\n",
        "## H2 Mean reversion: threshold grid (in-sample only)",
        fmt(grid[["window", "entry_z", "stop_loss", "annualised_return", "sharpe", "max_drawdown",
                  "win_rate", "n_trades"]]),
        f"\nSelected in-sample: window={int(best.window)}, entry Z={best.entry_z}, stop-loss={best.stop_loss:.0%}, "
        "exit at Z >= 0 or after 20 days.\n",
        "## H3 Statistical arbitrage: cointegration tests (in-sample formation period)",
        fmt(pair_stats[["pair", "return_correlation", "adf_p_log_a", "adf_p_log_b", "hedge_ratio",
                        "adf_p_spread", "engle_granger_p", "half_life_days", "cointegrated_5pct"]]),
        f"\n{pairs_note} Note how high return correlation does not imply cointegration.\n",
        "## Machine learning (holdout, expanding-window re-fits, threshold 0.5)",
        fmt(ml.drop(columns=["params"])),
        f"\nModel used for trading (chosen by in-sample CV AUC, not holdout): **{best_model}**. "
        "An AUC near 0.5 means no predictive power; compare accuracy with `base_rate_up` "
        "(always predicting 'up' would score that).\n",
        "![Calibration](figures/m03_ml_calibration.png)\n",
        "### Does the signal survive transaction costs?", fmt(costs.drop(columns=[])), "",
        "## Strategy comparison: holdout", fmt(hold),
        "\n![Holdout equity](figures/m03_holdout_equity.png)\n",
        "## Strategy comparison: all periods", fmt(comp),
        "\n## Significance vs equal-weight buy-and-hold (holdout, Newey-West t-test)",
        tests.round(3).to_markdown(),
        "\n## Performance by market environment (full period)", fmt(reg),
        "\n## Conclusions",
        "For each hypothesis state whether it is rejected using the criteria in "
        "`docs/research_hypotheses.md`. A negative result is acceptable if the method is sound. **[Your analysis]**",
    ]
    (config.REPORTS / "quant_research_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
