# Finance Intelligence Lab

**Institutional investment, quantitative research and financial risk analytics in Python, SQL, Excel and Power BI.**

An end-to-end analytics platform that collects real market, fundamental and macro data,
stores it in PostgreSQL, and uses it to construct and optimise portfolios, test systematic
trading strategies out of sample, and measure market and credit risk under stress, with
every result exported to a Power BI dashboard.

```
            Yahoo Finance · SEC EDGAR · FRED
                         │
                 collection & cleaning          Module 01
                         │
                  PostgreSQL database
          ┌──────────────┼──────────────┐
     Portfolio      Quantitative      Financial
     management       research          risk           Modules 02 · 03 · 04
          │              │                │
     optimisation    backtesting     VaR, credit,
                       engine        stress tests
          └──────────────┼──────────────┘
                 Power BI dashboard                   Module 05
                         │
                 research reports
```

## Modules

| # | Module | Highlights | Guide |
|---|---|---|---|
| 01 | Financial data infrastructure | 21 securities, 5+ years daily data, SEC XBRL financials with source-tag audit trail, 10 FRED series, 7 data-quality checks, PostgreSQL schema | [walkthrough](docs/modules/01_data_infrastructure.md) |
| 02 | Portfolio management & optimisation | Equal-weight, minimum-variance and maximum-Sharpe portfolios under position and sector limits, efficient frontier, 10,000-path Monte Carlo, rebalancing with costs, walk-forward evaluation | [walkthrough](docs/modules/02_portfolio_management.md) |
| 03 | Quantitative research & trading | Pre-registered hypotheses, momentum, mean reversion, cointegration pairs trading, logistic regression / random forest / XGBoost with purged time-series CV, event-driven backtester with costs, untouched holdout | [walkthrough](docs/modules/03_quantitative_research.md) |
| 04 | Financial risk & credit | Historical / parametric / Monte Carlo VaR and CVaR with Kupiec & Christoffersen backtests, 12 financial ratios, PD model on real default labels, Merton distance-to-default, ECL calculator, three-scenario stress test | [walkthrough](docs/modules/04_financial_risk.md) |
| 05 | Institutional analytics dashboard | Star-schema exports, DAX measures that reconcile with Python, five-page build guide | [walkthrough](docs/modules/05_dashboard.md) |

Research reports (generated with live numbers when you run the pipeline):
[portfolio](reports/portfolio_research_report.md) ·
[quantitative research](reports/quant_research_report.md) ·
[risk](reports/risk_assessment_report.md) ·
[data quality](reports/data_quality_report.md)

## Selected results
After running the pipeline, the key charts are saved in `reports/figures/`:

| | |
|---|---|
| ![Efficient frontier](reports/figures/m02_efficient_frontier.png) | ![Correlation](reports/figures/m02_correlation_heatmap.png) |
| ![Holdout equity](reports/figures/m03_holdout_equity.png) | ![VaR backtest](reports/figures/m04_var_backtest.png) |

## Quick start (macOS / Linux)

```bash
git clone https://github.com/<your-username>/finance-intelligence-lab.git
cd finance-intelligence-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # on macOS also: brew install libomp  (needed by XGBoost)
cp .env.example .env                     # then edit SEC_USER_AGENT (and DATABASE_URL for Postgres)
python scripts/run_all.py                # Modules 01 -> 05, about 10 minutes
pytest                                   # 20 automated tests on a synthetic fixture
```
Step-by-step setup for beginners: [docs/setup_guide.md](docs/setup_guide.md).

## Repository structure
```
├── src/fil/                 Python package
│   ├── config.py            universe, dates, constraints, cost assumptions
│   ├── data/                Module 01: collection, cleaning, database, quality report
│   ├── portfolio/           Module 02: metrics, optimisation, Monte Carlo, rebalancing
│   ├── quant/               Module 03: signals, pairs, ML, backtester, evaluation
│   ├── risk/                Module 04: market risk, ratios, credit, ECL, stress tests
│   └── dashboard/           Module 05: Power BI exports
├── scripts/                 run_module01.py ... run_module05.py, run_all.py
├── sql/schema.sql           PostgreSQL schema
├── notebooks/               guided notebook walkthrough
├── docs/                    module guides, data dictionary, hypotheses, Power BI guides
├── reports/                 generated reports, figures and tables
├── excel/                   generated Excel models (live formulas)
├── data/                    raw / processed / exports (git-ignored, rebuilt by the pipeline)
└── tests/                   pytest suite with a synthetic, test-only fixture
```

## Methodology principles
* **Reproducible:** one command rebuilds the database and every result from the original sources.
* **No look-ahead:** trading signals execute the next day; parameters, pairs and ML
  hyperparameters are chosen in-sample and evaluated once on a holdout from July 2024.
* **Realistic costs:** 5 bps commission + 5 bps slippage on every trade.
* **No fabricated data:** outliers are flagged, not deleted; missing financial values stay
  missing; the PD model uses a real labelled bankruptcy dataset, and anything judgemental
  (the credit scorecard, the illustrative loan book) is labelled as such.
* **Negative results are reported**, with the criteria for rejecting each hypothesis written down in advance.

## Data sources
Yahoo Finance via `yfinance` (prices), SEC EDGAR XBRL API (financial statements), FRED (macro),
UCI Machine Learning Repository dataset 572 (Taiwanese bankruptcy, CC BY 4.0). Raw and processed
data are not committed; they are downloaded by the pipeline under each provider's terms.
MSCI World is represented by the iShares MSCI World ETF (URTH) as a proxy.

## Disclaimer
Educational research project. Nothing here is investment advice.

## License
MIT
