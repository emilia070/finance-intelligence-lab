"""Module 04 pipeline: market risk, VaR backtesting, ratio analysis, credit models,
expected credit loss and stress testing.
Usage: python scripts/run_module04.py  (after Modules 01 and 02)
"""
import logging

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

from fil import config
from fil.data import database as db
from fil.excel_utils import INPUT_FILL, autosize, write_df
from fil.plotting import NEUTRAL, SERIES, plt, save
from fil.risk import credit as CR
from fil.risk import ecl as ECL
from fil.risk import market as MR
from fil.risk import ratios as RA
from fil.risk import stress as ST

log = logging.getLogger("module04")
OUT, TAB = config.DATA_PROCESSED, config.TABLES
# Illustrative loan book assumptions (NOT data): EUR 10m senior unsecured exposure
# to each company; LGD 45% = Basel foundation-IRB value for senior unsecured claims.
EAD_PER_OBLIGOR = 10_000_000
LGD_SENIOR_UNSECURED = 0.45


def main() -> None:
    eng = db.get_engine()
    tick = config.tickers()
    px_all = db.read_prices(eng)
    prices = px_all[tick].dropna()
    rets = prices.pct_change().dropna()
    mret = px_all[config.MARKET_BENCHMARK].pct_change().reindex(rets.index)
    macro = db.read_macro(eng)
    vix = macro.get("VIXCLS")

    weights_db = pd.read_sql("SELECT * FROM portfolio_weights WHERE strategy IN "
                             "('equal_weight','min_variance','max_sharpe')", eng)
    weights = {s: g.set_index("ticker")["weight"] for s, g in weights_db.groupby("strategy")}
    if not weights:
        raise SystemExit("Run scripts/run_module02.py first (portfolio weights missing).")

    # ---------------- 4.1 market risk
    risk = pd.DataFrame({s: MR.risk_summary(rets, w, mret) for s, w in weights.items()}).T
    risk.to_csv(TAB / "m04_market_risk_summary.csv")
    bt_rows, exc_frames = [], []
    for s, w in weights.items():
        r = (rets[w.index] @ w)
        for a in (0.95, 0.99):
            f = MR.rolling_var_forecasts(r, a)
            for method in ("hist", "param"):
                k = MR.kupiec_pof(f[f"{method}_exception"], a)
                c = MR.christoffersen_independence(f[f"{method}_exception"])
                last250 = int(f[f"{method}_exception"].iloc[-250:].sum())
                bt_rows.append({"strategy": s, "confidence": a, "method": method, **k, **c,
                                "exceptions_last_250d": last250,
                                "basel_zone_last_250d": MR.basel_traffic_light(last250) if a == 0.99 else None})
            exc_frames.append(f.assign(strategy=s, confidence=a))
    var_bt = pd.DataFrame(bt_rows)
    var_bt.to_csv(TAB / "m04_var_backtest.csv", index=False)
    exc = pd.concat(exc_frames)
    exc.to_csv(OUT / "m04_var_forecasts.csv")

    main_s = "max_sharpe"
    f = exc[(exc.strategy == main_s) & (exc.confidence == 0.99)]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(f.index, f["return"], color=NEUTRAL, lw=0.8, label="Daily return")
    ax.plot(f.index, -f["hist_var"], color=SERIES[0], label="-VaR 99% (historical, 250d)")
    ax.plot(f.index, -f["param_var"], color=SERIES[1], label="-VaR 99% (parametric)")
    hits = f[f.hist_exception]
    ax.scatter(hits.index, hits["return"], color=SERIES[7], s=18, zorder=5, label="Exception (historical)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("VaR backtest: maximum Sharpe portfolio, 99% one-day VaR")
    ax.legend(ncol=2, fontsize=8)
    save(fig, config.FIGURES / "m04_var_backtest.png")

    # ---------------- 4.2 ratios
    fin = db.read_financials(eng)
    ratios = RA.compute_ratios(fin[fin.ticker.isin(config.RATIO_COMPANIES)])
    ratios.to_csv(OUT / "m04_financial_ratios.csv", index=False)

    # ---------------- 4.3 credit
    pd_model = None
    try:
        tw = CR.load_taiwan_bankruptcy()
        pd_model = CR.fit_pd_model(tw)
        pd_model["calibration"].to_csv(TAB / "m04_pd_model_calibration.csv", index=False)
        pd_model["coefficients"].to_csv(TAB / "m04_pd_model_coefficients.csv", header=["coefficient"])
        pd.DataFrame(pd_model["threshold_metrics"]).T.to_csv(TAB / "m04_pd_model_thresholds.csv")
        cal = pd_model["calibration"]
        fig, ax = plt.subplots(figsize=(5.5, 5))
        m = max(cal.max().max(), 0.05) * 1.1
        ax.plot([0, m], [0, m], color=NEUTRAL, ls="--", lw=1, label="Perfect calibration")
        ax.plot(cal.mean_predicted_pd, cal.observed_default_rate, marker="o", color=SERIES[0], label="Logistic PD model")
        ax.set_xlabel("Predicted PD (test-set decile)")
        ax.set_ylabel("Observed default rate")
        ax.set_title("PD model calibration (Taiwan bankruptcy data)")
        ax.legend()
        save(fig, config.FIGURES / "m04_pd_calibration.png")
    except Exception as exc_:  # download blocked etc.: document, never fabricate
        log.warning("Labelled PD model skipped: %s. Place data.csv in data/raw/credit/.", exc_)

    merton = CR.merton_table(fin, px_all, config.RATIO_COMPANIES)
    merton.to_csv(OUT / "m04_merton_pd.csv", index=False)
    score = CR.illustrative_scorecard(ratios)
    score.to_csv(OUT / "m04_illustrative_scorecard.csv", index=False)

    # ---------------- 4.4 ECL
    book = merton[["ticker", "pd_used"]].rename(columns={"ticker": "obligor", "pd_used": "pd"})
    book["lgd"], book["ead"] = LGD_SENIOR_UNSECURED, EAD_PER_OBLIGOR
    ecl_book, ecl_total = ECL.portfolio_ecl(book)
    ecl_book.to_csv(OUT / "m04_ecl_by_obligor.csv", index=False)
    sens = ECL.sensitivity_grid(book)
    sens.to_csv(TAB / "m04_ecl_sensitivity.csv")

    # ---------------- 4.5 stress
    d_rate = macro["DGS10"].reindex(rets.index).ffill().diff()
    betas = ST.factor_betas(rets, mret, d_rate)
    betas.to_csv(TAB / "m04_factor_betas.csv")
    port_st = ST.portfolio_stress(weights, rets, betas, vix, config.INITIAL_CAPITAL)
    port_st.to_csv(OUT / "m04_stress_portfolio.csv", index=False)
    latest = fin[fin.ticker.isin(config.RATIO_COMPANIES)].sort_values("reporting_period").groupby("ticker").tail(1)
    corp_st = ST.corporate_stress(latest)
    corp_st.to_csv(OUT / "m04_stress_corporate.csv", index=False)
    cred_st = ST.credit_stress(merton, betas, vix, rets, book)
    cred_st.to_csv(OUT / "m04_stress_credit.csv", index=False)

    write_excel(ecl_book, sens, port_st, ratios)
    write_report(risk, var_bt, ratios, pd_model, merton, score, ecl_total, sens, betas, port_st, corp_st, cred_st)
    log.info("Module 04 complete. Report: reports/risk_assessment_report.md")


def write_excel(book, sens, port_st, ratios):
    wb = Workbook()
    ws = wb.active
    ws.title = "ECL_Calculator"
    ws["A1"] = "Expected Credit Loss calculator: ECL = PD x LGD x EAD"
    ws["A1"].font = Font(bold=True, size=13)
    ws["A2"] = ("Yellow cells are inputs. PDs default to the Merton market-implied PD (floored at 0.03%); "
                "EAD and LGD are illustrative assumptions.")
    ws["A4"], ws["B4"] = "Global PD multiplier", 1.0
    ws["A5"], ws["B5"] = "Global LGD override (blank = use row LGD)", None
    for c in ("B4", "B5"):
        ws[c].fill = INPUT_FILL
    hdr = ["Obligor", "PD (input)", "LGD (input)", "EAD (input)", "PD used", "LGD used", "ECL", "ECL % of EAD"]
    for j, h in enumerate(hdr, start=1):
        ws.cell(row=7, column=j, value=h).font = Font(bold=True)
    for i, r in enumerate(book.itertuples(), start=8):
        ws.cell(row=i, column=1, value=r.obligor)
        for col, val, fmt in ((2, r.pd, "0.000%"), (3, r.lgd, "0%"), (4, r.ead, "#,##0")):
            c = ws.cell(row=i, column=col, value=float(val))
            c.number_format, c.fill = fmt, INPUT_FILL
        ws.cell(row=i, column=5, value=f"=MIN(B{i}*$B$4,1)").number_format = "0.000%"
        ws.cell(row=i, column=6, value=f'=IF($B$5="",C{i},$B$5)').number_format = "0%"
        ws.cell(row=i, column=7, value=f"=E{i}*F{i}*D{i}").number_format = "#,##0"
        ws.cell(row=i, column=8, value=f"=G{i}/D{i}").number_format = "0.000%"
    last = 7 + len(book)
    ws.cell(row=last + 2, column=1, value="Portfolio total").font = Font(bold=True)
    ws.cell(row=last + 2, column=4, value=f"=SUM(D8:D{last})").number_format = "#,##0"
    ws.cell(row=last + 2, column=7, value=f"=SUM(G8:G{last})").number_format = "#,##0"
    ws.cell(row=last + 2, column=8, value=f"=G{last + 2}/D{last + 2}").number_format = "0.000%"
    autosize(ws)
    write_df(wb.create_sheet("ECL_Sensitivity"), sens, number_format="#,##0")
    write_df(wb.create_sheet("Portfolio_Stress"), port_st, index=False, number_format="0.0000")
    write_df(wb.create_sheet("Financial_Ratios"), ratios, index=False, number_format="0.000")
    wb.save(config.EXCEL / "module04_risk_and_ecl.xlsx")


def write_report(risk, var_bt, ratios, pd_model, merton, score, ecl_total, sens, betas, port_st, corp_st, cred_st):
    r = lambda df: df.round(4).to_markdown()  # noqa: E731
    latest = ratios.sort_values("fiscal_year").groupby("ticker").tail(1).set_index("ticker")
    lines = [
        "# Risk Assessment Report (Module 04)",
        "_Auto-generated by `scripts/run_module04.py`. Add interpretation where marked **[Your analysis]**._\n",
        "## 1. Market risk (one-day horizon, fraction of portfolio value)",
        r(risk),
        "\n### VaR validation (rolling 250-day forecasts vs realised returns)",
        "Kupiec tests whether the number of exceptions matches the confidence level; Christoffersen "
        "tests whether exceptions cluster. p < 0.05 rejects the model. Basel zones apply to 99% VaR.\n",
        var_bt.round(4).to_markdown(index=False),
        "\n![VaR backtest](figures/m04_var_backtest.png)\n",
        "## 2. Corporate financial analysis (latest fiscal year)",
        r(latest[["current_ratio", "quick_ratio", "gross_margin", "operating_margin", "net_margin", "roa", "roe",
                  "debt_to_equity", "net_debt_to_ebitda", "interest_coverage", "asset_turnover", "receivables_turnover"]]),
        "\nFull history: `data/processed/m04_financial_ratios.csv`. Interpret relative to industry "
        "(e.g. Walmart's low margins and high asset turnover are normal for retail). **[Your analysis]**\n",
        "## 3. Credit risk",
        "### 3a. Logistic PD model on real default labels (Taiwan bankruptcy dataset, UCI id 572)",
    ]
    if pd_model:
        tm = pd.DataFrame(pd_model["threshold_metrics"]).T
        lines += [
            f"Observations: {pd_model['n_obs']:,}; default rate {pd_model['default_rate']:.2%}; "
            f"features: {', '.join(pd_model['features'])}.",
            f"* ROC-AUC: CV {pd_model['cv_auc']:.3f}, test {pd_model['test_auc']:.3f}",
            f"* Brier score: {pd_model['test_brier']:.4f} (naive constant-PD benchmark {pd_model['brier_naive']:.4f})",
            tm.round(3).to_markdown(), "\n![PD calibration](figures/m04_pd_calibration.png)\n",
            "This model is trained on Taiwanese firms with pre-normalised ratios, so it is used to demonstrate "
            "PD estimation and validation, not to score the US companies below.\n"]
    else:
        lines += ["_Skipped: the dataset could not be downloaded. Place `data.csv` from UCI dataset 572 in "
                  "`data/raw/credit/` and re-run. No labels were fabricated._\n"]
    lines += [
        "### 3b. Market-implied PD (Merton / Bharath-Shumway naive model)",
        merton.round(6).to_markdown(index=False),
        "\n### 3c. Illustrative scorecard (expert weights, NOT estimated from defaults)",
        score[["ticker", "score", "band"] + [c for c in score.columns if c.startswith("pts_")]].to_markdown(index=False),
        "\n## 4. Expected Credit Loss (illustrative EUR 10m exposure per company, LGD 45%)",
        f"Total EAD EUR {ecl_total['total_ead']:,.0f}; total ECL EUR {ecl_total['total_ecl']:,.0f} "
        f"({ecl_total['ecl_rate']:.4%} of exposure).\n",
        "Sensitivity of portfolio ECL (EUR) to PD multipliers and LGD:\n", sens.round(0).to_markdown(),
        "\nLive calculator: `excel/module04_risk_and_ecl.xlsx`. See the module guide for how this simplified "
        "calculation differs from IFRS 9.\n",
        "## 5. Stress testing",
        "### Factor sensitivities (daily regression on market return and change in 10y yield)",
        r(betas),
        "\n### Portfolio impact (EUR 100m)", port_st.round(4).to_markdown(index=False),
        "\n### Corporate cash flow and debt sustainability", corp_st.round(3).to_markdown(index=False),
        "\n### Credit losses under stress", cred_st.round(6).to_markdown(index=False),
        "\n### Transmission mechanisms",
        "Equity shocks hit portfolios through beta; higher rates raise interest costs and reduce valuations; "
        "lower revenue with sticky costs compresses margins (operating leverage), reducing EBITDA and free "
        "cash flow; weaker equity and higher volatility shrink the distance to default, raising PDs and ECL. "
        "**[Your analysis]**",
    ]
    (config.REPORTS / "risk_assessment_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
