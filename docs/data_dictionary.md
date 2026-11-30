# Data Dictionary (Module 01)

Every table lives in the PostgreSQL database defined in [`sql/schema.sql`](../sql/schema.sql).
The same data is also saved as CSV in `data/processed/`.

Conventions: dates are `YYYY-MM-DD` (exchange local date, no time zone). Prices are in
USD as quoted. Financial statement values are in USD (not thousands or millions).
Missing values are `NULL` and are never silently filled.

## companies
| Column | Type | Description | Source |
|---|---|---|---|
| company_id | integer | Surrogate key, assigned in `fil/config.py` order | internal |
| company_name | text | Legal name | internal |
| ticker | text | Yahoo Finance symbol (indices start with `^`) | Yahoo |
| sector | text | Sector as defined in the project plan (not GICS) | internal |
| industry | text | Industry description | internal |
| security_type | text | `equity`, `index` or `etf` | internal |
| in_core_universe | bool | TRUE for the 15 research companies; FALSE for pair extras (PEP, V, MA) and benchmarks | internal |
| cik | integer | SEC Central Index Key | SEC |

## stock_prices
| Column | Type | Description |
|---|---|---|
| date | date | Trading day |
| ticker | text | Security symbol |
| open, high, low | float | Daily prices, split adjusted |
| close | float | Closing price, split adjusted, NOT dividend adjusted |
| adjusted_close | float | Close adjusted for splits and dividends. **Use this for returns.** |
| volume | bigint | Shares traded (0 for indices on Yahoo) |
| outlier_flag | bool | TRUE if the daily return was flagged as extreme (see quality report). Row is kept. |
| ohlc_flag | bool | TRUE if OHLC values are internally inconsistent (e.g. high < close) |

## financial_statements (annual, from 10-K filings)
| Column | Description | Reported or derived |
|---|---|---|
| reporting_period | Fiscal year end date | reported |
| fiscal_year | Calendar year of the fiscal year end (Walmart FY ending Jan-2025 = 2025) | derived |
| revenue | Total revenue (banks: total net revenue) | reported |
| cost_of_revenue | Cost of revenue / COGS | reported |
| gross_profit | Gross profit, or revenue minus cost of revenue | reported / derived |
| ebit | Operating income (`OperatingIncomeLoss`). Banks usually do not report it. | reported |
| depreciation_amortization | D&A from the cash flow statement | reported |
| ebitda | `ebit + depreciation_amortization`; NULL if either is missing | derived |
| interest_expense | Interest expense | reported |
| net_income | Net income attributable to the parent | reported |
| total_assets, current_assets | Balance sheet totals | reported |
| cash | Cash and cash equivalents | reported |
| short_term_investments | Marketable securities, current | reported |
| receivables | Accounts receivable, net, current | reported |
| inventory | Inventory, net | reported |
| total_liabilities | Total liabilities, or (liabilities + equity) - equity incl. NCI | reported / derived |
| current_liabilities | Current liabilities | reported |
| total_debt | Long-term debt incl. current portion + short-term borrowings / commercial paper. Excludes lease liabilities. | derived |
| equity | Shareholders' equity attributable to parent | reported |
| operating_cash_flow | Net cash from operating activities | reported |
| capital_expenditure | Purchases of property, plant and equipment (positive number = cash outflow) | reported |
| free_cash_flow | `operating_cash_flow - capital_expenditure` | derived |
| diluted_shares | Weighted average diluted shares outstanding (used for market cap in the Merton model) | reported |

The exact XBRL tag used for every value is kept in `data/processed/financials_clean.csv`
(columns ending in `__tag`) and summarised in the data quality report.

## economic_indicators and indicator_catalog
Long format: one row per (indicator, date). `indicator` is the FRED series ID.

| Series | Meaning | Frequency | Used in |
|---|---|---|---|
| DGS3MO | 3-month T-bill yield, % | daily | risk-free rate (Sharpe, Sortino) |
| DGS2, DGS10, T10Y2Y | Treasury yields and curve slope, % | daily | stress testing, regimes |
| FEDFUNDS | Effective fed funds rate, % | monthly | context |
| CPIAUCSL | CPI index | monthly | inflation context |
| UNRATE | Unemployment rate, % | monthly | stress testing |
| GDPC1 | Real GDP | quarterly | stress testing |
| BAA10Y | Baa corporate spread over 10y Treasury, % | daily | credit risk context |
| VIXCLS | VIX volatility index | daily | market regimes |

## Supporting tables
* **corporate_actions**: dividends and split ratios by date (from Yahoo).
* **data_quality_issues**: one row per issue found by the cleaning checks.
* **portfolio_weights**, **transactions**, **model_outputs**: written by Modules 02-04.
