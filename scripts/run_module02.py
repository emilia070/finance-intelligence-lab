"""Module 02 pipeline: asset analysis, correlation, three portfolios, constraints,
efficient frontier, Monte Carlo, rebalancing, evaluation, Excel model and report.

Usage: python scripts/run_module02.py   (needs Module 01 to have run first)
"""
import logging

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from openpyxl import Workbook

from fil import config
from fil.data import database as db
from fil.excel_utils import INPUT_FILL, autosize, write_df
from fil.plotting import DIVERGING, NEUTRAL, SERIES, plt, save
from fil.portfolio import evaluation as E
from fil.portfolio import metrics as M
from fil.portfolio import montecarlo as MC
from fil.portfolio import optimisation as O
from fil.portfolio import rebalancing as R

log = logging.getLogger("module02")
OUT = config.DATA_PROCESSED
NAMES = {"equal_weight": "A: Equal weight", "min_variance": "B: Minimum variance",
         "max_sharpe": "C: Maximum Sharpe"}


def main() -> None:
    eng = db.get_engine()
    tickers = config.tickers()
    sectors = config.sector_map()
    px_all = db.read_prices(eng)
    prices = px_all[tickers].dropna()
    market = px_all[config.MARKET_BENCHMARK].reindex(prices.index)
    rf_daily = db.risk_free_daily(eng).reindex(prices.index).ffill().bfill()
    rets = M.simple_returns(prices)
    rf_annual = float(rf_daily.mean() * config.TRADING_DAYS)
    log.info("Sample %s to %s, %d days, mean rf %.2f%%", prices.index[0].date(),
             prices.index[-1].date(), len(rets), rf_annual * 100)

    # ---- 2.1 asset analysis
    assets = M.asset_summary(prices, market, rf_daily)
    assets.insert(0, "sector", assets.index.map(sectors))
    assets.to_csv(OUT / "m02_asset_metrics.csv", index_label="ticker")
    M.period_returns(prices, "W-FRI").to_csv(OUT / "m02_weekly_returns.csv")
    M.period_returns(prices, "ME").to_csv(OUT / "m02_monthly_returns.csv")

    # ---- 2.2 correlation
    corr, cov_d = rets.corr(), rets.cov()
    corr.to_csv(OUT / "m02_correlation.csv")
    (cov_d * config.TRADING_DAYS).to_csv(OUT / "m02_covariance_annual.csv")
    sec_rets = rets.T.groupby(rets.columns.map(sectors)).mean().T
    sec_corr = sec_rets.corr()
    sec_corr.to_csv(OUT / "m02_sector_correlation.csv")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(tickers)), tickers, rotation=90)
    ax.set_yticks(range(len(tickers)), tickers)
    ax.grid(False)
    for i in range(len(tickers)):
        for j in range(len(tickers)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="#191919")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlation of daily returns")
    ax.set_title("Correlation of daily returns")
    save(fig, config.FIGURES / "m02_correlation_heatmap.png")

    # ---- 2.3 / 2.4 portfolios and constraint checks (full-sample inputs)
    mu, cov = O.estimate_inputs(rets)
    w = {"equal_weight": O.equal_weight(tickers),
         "min_variance": O.min_variance(cov, sectors),
         "max_sharpe": O.max_sharpe(mu, cov, rf_annual, sectors)}
    weights = pd.DataFrame(w)
    weights.to_csv(OUT / "m02_weights.csv", index_label="ticker")
    checks = pd.concat({k: O.check_constraints(v, sectors) for k, v in w.items()}, names=["strategy"])
    checks.to_csv(config.TABLES / "m02_constraint_checks.csv")
    assert checks["satisfied"].all(), "A constraint is violated: see m02_constraint_checks.csv"
    ex_ante = pd.DataFrame({k: O.portfolio_stats(v.values, mu, cov, rf_annual) for k, v in w.items()}).T
    ex_ante.to_csv(config.TABLES / "m02_ex_ante_stats.csv")

    # ---- 2.5 efficient frontier
    frontier = O.efficient_frontier(mu, cov, sectors, n_points=100)
    cloud = O.random_feasible_portfolios(mu, cov, sectors, n=3000)
    frontier.to_csv(OUT / "m02_efficient_frontier.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(cloud.volatility, cloud.expected_return, s=4, color=NEUTRAL, alpha=0.35,
               label="Random feasible portfolios")
    ax.plot(frontier.volatility, frontier.expected_return, color=SERIES[0], label="Efficient frontier (constrained)")
    for (k, st), col in zip(ex_ante.iterrows(), SERIES[1:4]):
        ax.scatter(st.volatility, st.expected_return, s=80, color=col, edgecolor="white", linewidth=2,
                   zorder=5, label=NAMES[k])
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Expected annual return (historical mean)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Efficient frontier with investment constraints")
    ax.legend(loc="best")
    save(fig, config.FIGURES / "m02_efficient_frontier.png")

    # ---- 2.6 Monte Carlo
    mc_rows, mc_values = [], {}
    for dist in ("normal", "t"):
        for k, wk in w.items():
            vals = MC.simulate_terminal_values(wk, rets.mean(), cov_d, n_sims=10_000, dist=dist)
            mc_values[(k, dist)] = vals
            mc_rows.append({"strategy": k, "distribution": dist, **MC.summarise(vals)})
    mc = pd.DataFrame(mc_rows)
    mc.to_csv(OUT / "m02_monte_carlo_summary.csv", index=False)
    pd.DataFrame({f"{k}_{d}": v for (k, d), v in mc_values.items()}).to_csv(
        OUT / "m02_monte_carlo_terminal_values.csv", index_label="simulation")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, sharex=True)
    for ax, (k, col) in zip(axes, zip(w, SERIES[1:4])):
        v = mc_values[(k, "normal")] / 1e6
        ax.hist(v, bins=80, color=col, alpha=0.9)
        for p, ls in ((5, "--"), (50, "-"), (95, "--")):
            ax.axvline(np.percentile(v, p), color="#191919", lw=1, ls=ls)
        ax.axvline(100, color="#ec4647", lw=1.2)
        ax.set_title(NAMES[k])
        ax.set_xlabel("Value after 1 year (EUR m)")
    axes[0].set_ylabel("Simulations")
    fig.suptitle("Monte Carlo: 10,000 one-year paths from EUR 100m (lines: 5th, 50th, 95th pct; red = start)",
                 x=0.01, ha="left", fontsize=11)
    fig.subplots_adjust(top=0.82)
    save(fig, config.FIGURES / "m02_monte_carlo.png")

    # ---- 2.7 rebalancing example: max-Sharpe portfolio bought one year ago, now drifted
    start_i = max(0, len(prices) - config.TRADING_DAYS)
    p0, p1 = prices.iloc[start_i], prices.iloc[-1]
    shares0 = w["max_sharpe"] * config.INITIAL_CAPITAL / p0
    rb_table, rb_summary = R.rebalance(shares0, p1, w["max_sharpe"], threshold=0.0)
    rb_table.to_csv(config.TABLES / "m02_rebalancing_trades.csv", index_label="ticker")
    pd.Series(rb_summary).to_csv(config.TABLES / "m02_rebalancing_summary.csv", header=["value"])

    # ---- Evaluation on identical periods
    static = E.static_backtest(rets, w)
    wf, wf_weights = E.walk_forward(rets, sectors, rf_daily)
    mret = M.simple_returns(market)
    perf_static = E.performance_table(static, mret, rf_daily)
    perf_wf = E.performance_table(wf, mret, rf_daily)
    bench = E.performance_table(mret.reindex(wf.index).to_frame("sp500"), mret, rf_daily)
    perf_wf = pd.concat([perf_wf, bench])
    perf_static.to_csv(config.TABLES / "m02_performance_in_sample.csv")
    perf_wf.to_csv(config.TABLES / "m02_performance_walk_forward.csv")
    wf.assign(sp500=mret.reindex(wf.index)).to_csv(OUT / "m02_walk_forward_returns.csv")
    wf_weights.to_csv(OUT / "m02_walk_forward_weights.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    for (k, col) in zip(w, SERIES[1:4]):
        ax.plot((1 + wf[k]).cumprod(), color=col, label=NAMES[k])
    ax.plot((1 + mret.reindex(wf.index)).cumprod(), color=NEUTRAL, label="S&P 500")
    ax.set_title("Walk-forward growth of 1 (quarterly re-optimisation, after costs)")
    ax.legend()
    save(fig, config.FIGURES / "m02_walk_forward_growth.png")

    # ---- persist weights to the database
    run_date = prices.index[-1].date()
    w_long = weights.reset_index(names="ticker").melt(id_vars="ticker", var_name="strategy", value_name="weight")
    w_long["as_of_date"] = run_date
    with eng.begin() as conn:
        conn.exec_driver_sql("DELETE FROM portfolio_weights")
    pd.concat([w_long, wf_weights.assign(strategy=lambda d: "wf_" + d.strategy)]).to_sql(
        "portfolio_weights", eng, if_exists="append", index=False)

    write_excel(assets, corr, cov, mu, weights, checks, mc, rb_table, perf_wf, rf_annual)
    write_report(prices, assets, sec_corr, weights, ex_ante, mc, rb_summary, perf_static, perf_wf, rf_annual)
    log.info("Module 02 complete. Report: reports/portfolio_research_report.md")


def write_excel(assets, corr, cov, mu, weights, checks, mc, rb, perf, rf):
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    for i, line in enumerate([
        "Finance Intelligence Lab: Module 02 portfolio model",
        "Sheet 'Portfolio_Model' recalculates expected return and volatility live.",
        "Edit the yellow weight cells (column C) to test your own allocation.",
        "Inputs: annualised mean returns and covariance from daily Adjusted Close returns.",
        f"Risk-free rate (average 3m T-bill over the sample): {rf:.4%}",
    ], start=1):
        ws.cell(row=i, column=1, value=line)
    write_df(wb.create_sheet("Asset_Metrics"), assets, number_format="0.0000")
    write_df(wb.create_sheet("Correlation"), corr, number_format="0.00")

    # live model
    ws = wb.create_sheet("Portfolio_Model")
    n = len(mu)
    tick = list(mu.index)
    ws["A1"], ws["B1"], ws["C1"] = "Ticker", "Exp. return", "Weight (edit)"
    ws["D1"], ws["E1"] = "Sigma*w", "Max-Sharpe weight"
    first_cov_col = 7  # covariance matrix starts in column G
    ws.cell(row=1, column=first_cov_col - 1, value="Weights row ->")
    for j, t in enumerate(tick):
        col = first_cov_col + j
        ws.cell(row=1, column=col, value=f"=C{2 + j}")   # weight row linked to column C
    for i, t in enumerate(tick):
        r = 2 + i
        ws.cell(row=r, column=1, value=t)
        ws.cell(row=r, column=2, value=float(mu[t])).number_format = "0.00%"
        c = ws.cell(row=r, column=3, value=float(weights.loc[t, "equal_weight"]))
        c.number_format, c.fill = "0.00%", INPUT_FILL
        ws.cell(row=r, column=5, value=float(weights.loc[t, "max_sharpe"])).number_format = "0.00%"
        ws.cell(row=r, column=first_cov_col - 1, value=t)
        for j, u in enumerate(tick):
            ws.cell(row=r, column=first_cov_col + j, value=float(cov.loc[t, u])).number_format = "0.0000"
        from openpyxl.utils import get_column_letter as L
        row_rng = f"{L(first_cov_col)}{r}:{L(first_cov_col + n - 1)}{r}"
        w_row = f"${L(first_cov_col)}$1:${L(first_cov_col + n - 1)}$1"
        ws.cell(row=r, column=4, value=f"=SUMPRODUCT({row_rng},{w_row})")
    last = 1 + n
    ws.cell(row=last + 2, column=1, value="Sum of weights")
    ws.cell(row=last + 2, column=3, value=f"=SUM(C2:C{last})").number_format = "0.00%"
    ws.cell(row=last + 3, column=1, value="Portfolio expected return")
    ws.cell(row=last + 3, column=3, value=f"=SUMPRODUCT(B2:B{last},C2:C{last})").number_format = "0.00%"
    ws.cell(row=last + 4, column=1, value="Portfolio volatility")
    ws.cell(row=last + 4, column=3, value=f"=SQRT(SUMPRODUCT(C2:C{last},D2:D{last}))").number_format = "0.00%"
    ws.cell(row=last + 5, column=1, value="Risk-free rate")
    c = ws.cell(row=last + 5, column=3, value=rf)
    c.number_format, c.fill = "0.00%", INPUT_FILL
    ws.cell(row=last + 6, column=1, value="Sharpe ratio")
    ws.cell(row=last + 6, column=3, value=f"=(C{last + 3}-C{last + 5})/C{last + 4}").number_format = "0.00"
    ws.cell(row=last + 7, column=1, value="Max stock weight (limit 15%)")
    ws.cell(row=last + 7, column=3, value=f"=MAX(C2:C{last})").number_format = "0.00%"
    ws.cell(row=last + 8, column=1, value="Min stock weight (limit 2%)")
    ws.cell(row=last + 8, column=3, value=f"=MIN(C2:C{last})").number_format = "0.00%"
    autosize(ws)

    write_df(wb.create_sheet("Weights"), weights, number_format="0.00%")
    write_df(wb.create_sheet("Constraint_Checks"), checks.reset_index(), index=False)
    write_df(wb.create_sheet("Monte_Carlo"), mc, index=False, number_format="#,##0.00")
    write_df(wb.create_sheet("Rebalancing"), rb, number_format="#,##0.00")
    write_df(wb.create_sheet("Walk_Forward_Perf"), perf, number_format="0.0000")
    wb.save(config.EXCEL / "module02_portfolio_model.xlsx")


def _pct(x):
    return f"{x:.1%}"


def write_report(prices, assets, sec_corr, weights, ex_ante, mc, rb, perf_s, perf_wf, rf):
    def best(df, col, high=True):
        s = df.loc[list(NAMES), col].astype(float)
        k = s.idxmax() if high else s.idxmin()
        return f"{NAMES[k]} ({s[k]:.2f})" if "sharpe" in col or "sortino" in col or "calmar" in col else f"{NAMES[k]} ({_pct(s[k])})"

    upper = sec_corr.where(~np.eye(len(sec_corr), dtype=bool)).stack()
    mcn = mc[mc.distribution == "normal"].set_index("strategy")
    mct = mc[mc.distribution == "t"].set_index("strategy")
    lines = [
        "# Portfolio Research Report (Module 02)",
        f"_Auto-generated from data {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}. "
        "All figures come from `scripts/run_module02.py`; interpretation sections marked "
        "**[Your analysis]** are for you to write after reading the numbers._\n",
        "## 1. Universe and method",
        "15 large-cap US equities across 8 sectors; daily Adjusted Close returns; risk-free rate = "
        f"average 3-month T-bill over the sample ({_pct(rf)}). Optimisation with SciPy SLSQP under: "
        "long-only, 2%-15% per stock, max 35% per sector, fully invested.\n",
        "## 2. Individual assets",
        assets[["sector", "annualised_return", "annualised_volatility", "beta", "max_drawdown",
                "hist_var_95_1d", "sharpe", "sortino", "calmar"]].astype({"annualised_return": float}).round(3).to_markdown(),
        "\n![Correlation heatmap](figures/m02_correlation_heatmap.png)\n",
        "## 3. Correlation and diversification",
        f"Most correlated sector pair: **{upper.idxmax()[0]} / {upper.idxmax()[1]}** ({upper.max():.2f}). "
        f"Least correlated: **{upper.idxmin()[0]} / {upper.idxmin()[1]}** ({upper.min():.2f}).",
        "Portfolio variance is w'Σw: the off-diagonal (covariance) terms dominate as the number of "
        "assets grows, so adding assets with low correlation to the rest reduces risk more than "
        "adding assets with low individual volatility. **[Your analysis]**\n",
        "## 4. The three portfolios (full-sample, ex-ante)",
        weights.map(_pct).to_markdown(),
        "\n" + ex_ante.round(3).to_markdown(),
        "\nAll constraints were verified programmatically (`reports/tables/m02_constraint_checks.csv`).\n",
        "![Efficient frontier](figures/m02_efficient_frontier.png)\n",
        "## 5. Efficient frontier",
        "Each point on the blue line is the lowest-risk constrained portfolio for a given expected "
        "return. Moving right along it buys extra expected return with extra volatility; the slope "
        "flattens because the constraints stop the optimiser concentrating in the highest-return "
        "stocks. Portfolios inside the grey cloud are inefficient: another portfolio offers more "
        "return for the same risk.\n",
        "## 6. Monte Carlo (10,000 one-year simulations, EUR 100m)",
        "| Strategy | 5th pct | Median | 95th pct | P(loss) normal | P(loss) fat-tailed t |",
        "|---|---|---|---|---|---|",
        *[f"| {NAMES[k]} | {mcn.at[k, 'p05_terminal_value'] / 1e6:,.1f}m | {mcn.at[k, 'median_terminal_value'] / 1e6:,.1f}m | "
          f"{mcn.at[k, 'p95_terminal_value'] / 1e6:,.1f}m | {_pct(mcn.at[k, 'prob_negative_return'])} | "
          f"{_pct(mct.at[k, 'prob_negative_return'])} |" for k in NAMES],
        "\n![Monte Carlo](figures/m02_monte_carlo.png)\n",
        "**Assumptions:** daily returns are multivariate normal (and, as a robustness check, "
        "Student-t with 5 degrees of freedom) with the historical mean and covariance; returns are "
        "independent day to day; no rebalancing or costs; the investor is fully hedged to EUR. "
        "Using historical means assumes the strong 2019-2025 returns of large US tech continue, "
        "which makes the upper percentiles optimistic.\n",
        "## 7. Rebalancing example",
        f"Max-Sharpe portfolio bought one year ago and left to drift: turnover to restore targets "
        f"{_pct(rb['turnover'])}, transaction costs EUR {rb['transaction_costs']:,.0f}, "
        f"max deviation after rebalancing {rb['max_abs_deviation_after']:.4%}. "
        "Trades: `reports/tables/m02_rebalancing_trades.csv`.\n",
        "## 8. Comparison on identical periods",
        "### In-sample (weights chosen with hindsight; flatters B and C)",
        perf_s.drop(columns=["start", "end"]).astype(float).round(3).to_markdown(),
        "\n### Walk-forward out-of-sample (quarterly re-optimisation on trailing 3 years, 10 bps costs)",
        perf_wf.drop(columns=["start", "end"]).astype(float).round(3).to_markdown(),
        "\n![Walk-forward](figures/m02_walk_forward_growth.png)\n",
        "### Which portfolio is best depends on the objective (walk-forward)",
        f"* Highest risk-adjusted return (Sharpe): {best(perf_wf, 'sharpe')}",
        f"* Highest absolute return: {best(perf_wf, 'annualised_return')}",
        f"* Lowest volatility: {best(perf_wf, 'annualised_volatility', high=False)}",
        f"* Shallowest drawdown: {best(perf_wf, 'max_drawdown')}",
        "\nCompare the in-sample and walk-forward tables: any drop in the optimised portfolios' "
        "Sharpe ratio out of sample reflects estimation error, the main practical weakness of "
        "mean-variance optimisation. **[Your analysis]**\n",
    ]
    (config.REPORTS / "portfolio_research_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
