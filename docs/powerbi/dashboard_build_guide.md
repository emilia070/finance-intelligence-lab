# Power BI Dashboard Build Guide (Module 05)

Power BI Desktop is Windows-only. On a Mac, use a Windows virtual machine (Parallels, UTM),
a university Windows lab PC, or build the report in the Power BI web service
(app.powerbi.com > Create > Paste or upload data) which works in any browser but has fewer
modelling features. The steps below are for Power BI Desktop.

## 0. Prepare the data
```bash
python scripts/run_all.py        # or run modules 01-05 one by one
```
All dashboard files are now in `data/exports/` (CSV star schema).

## 1. Load the tables
Home > Get data > Text/CSV, load every file in `data/exports/` (or Get data > Folder, point
to `data/exports`, then Combine & Transform is NOT needed: choose *Transform data* and load
each CSV as its own query). In Power Query make sure:
* `date` columns are type **Date**; `fiscal_year` is **Whole number**
* return, weight, VaR and ratio columns are **Decimal number**
* `ticker`, `strategy`, `scenario` are **Text**
* `hist_exception`, `param_exception`, `debt_sustainable`, `outlier_flag` are **True/False**

## 2. Model view: relationships (all one-to-many, single direction)
| From (one side) | To (many side) |
|---|---|
| dim_date[date] | fact_prices[date], fact_portfolio_daily[date], fact_strategy_equity[date], fact_var_daily[date] |
| dim_company[ticker] | fact_prices, fact_portfolio_weights, fact_asset_metrics, fact_financials, fact_ratios, fact_credit, fact_stress_corporate, fact_stress_credit (all on `ticker`), fact_correlation[ticker_a] |
| dim_strategy[strategy] | fact_portfolio_daily, fact_portfolio_weights, fact_strategy_equity, fact_strategy_metrics, fact_var_daily, fact_risk_summary, fact_stress_portfolio, fact_monte_carlo_values, fact_monte_carlo_summary (all on `strategy`) |

Mark `dim_date` as a date table (Table tools > Mark as date table > `date`).
Hide the key columns on fact tables so report builders always use the dimensions.

## 3. Measures
Create the `_Measures` table and paste every measure from [`dax_measures.md`](dax_measures.md).

## 4. Global filters (sync across pages: View > Sync slicers)
* **Date**: slicer on `dim_date[date]` (Between style) + `dim_date[period]` (In-sample / Holdout)
* **Company**: slicer on `dim_company[ticker]` (filter the slicer to `security_type = equity`)
* **Portfolio strategy**: slicer on `dim_strategy[strategy_name]`, *single select*, filtered to
  `strategy_type = portfolio` on pages 1, 2 and 4

## 5. Pages

Design rules: one question per visual, titles that state the takeaway, the same colour for
the same strategy on every page (Format > Data colors), no 3D or decorative visuals.

### Page 1: Executive Overview
*Question: how is the portfolio doing and how risky is it?*
* KPI cards: `Portfolio Value (EUR)`, `Annualised Return`, `Annualised Volatility`,
  `Sharpe Ratio`, `Max Drawdown`, `VaR 99 (EUR)`
* Line chart: `fact_portfolio_daily[value_eur]` by date, legend = strategy_name (allow multi-select on this visual only via *Edit interactions*)
* Area chart: `fact_portfolio_daily[drawdown]` by date
* Table: strategy_name x Annualised Return, Volatility, Sharpe, Max Drawdown
* Text box: 2-3 sentence takeaway

### Page 2: Portfolio Management
*Question: what do we hold and why?*
* Donut or bar: `[Weight]` by ticker for the selected strategy; second bar by `dim_company[sector]` with a constant line at 35%
* Matrix heatmap: rows `fact_correlation[ticker_a]`, columns `ticker_b`, values `correlation`, conditional formatting: diverging blue-white-red, min -1, centre 0, max 1
* Scatter: `fact_frontier` volatility (x) vs expected_return (y); add a second scatter series from `fact_asset_metrics` (annualised_volatility vs annualised_return) labelled by ticker
* Histogram: `fact_monte_carlo_values[terminal_value_eur]` binned (New group > Bins, size EUR 2m), filtered to distribution = normal; cards `MC 5th Percentile`, `MC Median`, `MC 95th Percentile`, `Monte Carlo P(Loss)`

### Page 3: Quantitative Research
*Question: did any trading idea work out of sample after costs?*
* Line chart: `fact_strategy_equity[equity_index]` by date, legend strategy_name, date slicer preset to the holdout
* Table: strategy_name x `Holdout Annual Return`, `Holdout Sharpe`, `Holdout Max Drawdown`, `Win Rate`, `Profit Factor`, `Annual Turnover`
* Clustered bar: `fact_strategy_regimes` sharpe by strategy, legend = regime (bull/bear, high/normal vol)
* Table: `fact_ml_metrics` (model, roc_auc, accuracy, base_rate_up, brier)
* Table: `fact_pairs_tests` (pair, return_correlation, engle_granger_p, cointegrated_5pct): shows correlation is not cointegration

### Page 4: Financial Risk
*Question: how much could we lose, and how bad is a crisis?*
* Cards: `VaR 99 Historical`, `VaR 99 Parametric`, `VaR 99 Monte Carlo`, `CVaR 99 Historical`, `Tracking Error`
* Line chart: `fact_var_daily[return]` and `-hist_var` by date (filter confidence = 0.99); cards `VaR Exceptions` vs `Expected Exceptions`
* Table: `fact_var_backtest` (method, confidence, exceptions, kupiec_p, christoffersen_p, basel_zone_last_250d)
* Clustered bar: `Stress P&L (EUR)` by scenario, legend strategy
* Table: `fact_credit` ticker, distance_to_default, pd_used, score, band, ecl
* What-if slicers `PD Multiplier` and `LGD` + card `ECL What-If` next to card `Total ECL`
* Bar: `Stressed ECL` by scenario

### Page 5: Company Analysis
*Question: how healthy are the companies behind the stocks?*
* Slicer: `fact_financials[fiscal_year]`
* Line chart: `Revenue (USD bn)` by fiscal_year, legend ticker
* Bar: `Total Debt (USD bn)` and `Net Debt to EBITDA` by ticker (two separate visuals, never a dual axis)
* Matrix: ticker x operating_margin, net_margin, roe, current_ratio, interest_coverage, debt_to_equity with conditional formatting
* Table: `fact_stress_corporate` for the selected company: scenario x ebitda, free_cash_flow_proxy, interest_coverage, debt_sustainable

## 6. Reconciliation (required: "all figures reconcile with the Python models")
Open `data/exports/reconciliation.csv`. For each row, read the value in Power BI (with the
date slicer covering the full period and the right strategy selected) and type it into
`power_bi_value`; set `matches` to TRUE if equal to 4 decimal places. Include the completed file
in the repo (`docs/powerbi/reconciliation_completed.csv`).

Known, expected differences: `VaR 99 Selected Dates` excludes the first 250 days (used to warm
up the rolling forecast), so it is close to, but not identical to, `VaR 99 Historical`.

## 7. Screenshots and publishing
* Export each page: File > Export > Export to PDF, and take PNG screenshots into `docs/powerbi/screenshots/`
* Commit the `.pbix` file to the repo if it is under 100 MB (GitHub's file limit)
* Reference the screenshots in the README so recruiters see the dashboard without Power BI
