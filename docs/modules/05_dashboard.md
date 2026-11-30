# Module 05: Institutional Analytics Dashboard (walkthrough)

**Goal:** put every result from Modules 02-04 in one interactive report that a portfolio
manager or risk committee could use, with every number traceable to the Python models.

1. `python scripts/run_module05.py` writes a *star schema* to `data/exports/`: small
   **dimension** tables that describe things (`dim_date`, `dim_company`, `dim_strategy`) and
   **fact** tables that hold numbers (`fact_prices`, `fact_portfolio_daily`, ...). Power BI
   filters flow from dimensions to facts, which is what makes the date, company and strategy
   slicers work on every page.
2. Follow [`docs/powerbi/dashboard_build_guide.md`](../powerbi/dashboard_build_guide.md) to load
   the files, create relationships and build the five pages.
3. Paste the measures from [`docs/powerbi/dax_measures.md`](../powerbi/dax_measures.md). Each one
   names the Python function it reproduces.
4. Fill in `data/exports/reconciliation.csv` to prove the dashboard matches Python.

Why the measures are written the way they are: Power BI recalculates every measure for the
current filter selection. The Sharpe, drawdown and annualised return measures recompute from
daily returns, so they stay correct when you change the date range, whereas a pre-computed
number would only be right for the full period.
