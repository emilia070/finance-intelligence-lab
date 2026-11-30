# Module 01: Financial Data Infrastructure (walkthrough)

**Goal:** build one trustworthy database that every later module reads from. If the data is
wrong, every portfolio, backtest and risk number built on top of it is wrong too, so this
module is about being careful and transparent rather than clever.

## What happens when you run `python scripts/run_module01.py`

```
Yahoo Finance ─┐
SEC EDGAR  ────┼─> data/raw/ (untouched copies) ─> cleaning + checks ─> data/processed/*.csv
FRED  ─────────┘                                                     └> PostgreSQL tables
                                                                     └> reports/data_quality_report.md
```

1. **Collect** (`src/fil/data/prices.py`, `sec.py`, `fred.py`)
   * Daily OHLC, Close, Adjusted Close and Volume for the 15 companies, 3 extra pair stocks
     (PEP, V, MA) and the benchmarks (S&P 500, Nasdaq-100, MSCI World ETF proxy).
   * Annual financial statements from SEC EDGAR's XBRL API (the structured data inside 10-K filings).
   * Ten macro series from FRED (T-bill rate, Treasury yields, VIX, unemployment and more).
   * Every raw file is saved unchanged in `data/raw/`, so any cleaning decision can be traced back.
2. **Clean and check** (`src/fil/data/cleaning.py`), the seven checks from Task 1.4.
3. **Load** (`src/fil/data/database.py`) into PostgreSQL using `sql/schema.sql`. The database is
   rebuilt from scratch every run, which is what makes it *reproducible*.
4. **Report** (`src/fil/data/quality.py`) writes the data quality report.

## Key concepts in plain language

**Close vs Adjusted Close.** When Apple split 4-for-1 in 2020 the share price dropped from
~$500 to ~$125 overnight, but nobody lost money. Yahoo's `Close` is already adjusted for
splits. `Adjusted Close` is also adjusted for dividends, so it measures the *total* return an
investor earned. We always compute returns from Adjusted Close.

**Why we flag instead of delete outliers.** A -26% day for Meta (Feb 2022 earnings) looks like
an error but is real. Deleting it would make Meta look safer than it is and understate risk.
So the code computes a *robust z-score* (how many "typical deviations" today's return is from
normal) and labels each extreme day as a market-wide event (the S&P 500 also moved >3%), an
index extreme or a stock-specific move to confirm against news.

**Split check.** For each split Yahoo records, we check that the price series does not jump on
the split date. If it did, the data would not be adjusted and returns would be garbage.

**XBRL tags.** Companies label the same number differently (Apple's revenue tag changed after
a 2018 accounting standard). The code tries a list of tags in order and records which one it
used, so you can show an interviewer exactly where each number came from.

**Missing values are not invented.** Banks don't report "operating income" or "cost of
revenue", so those cells stay empty and the quality report explains why. Derived numbers such
as EBITDA (= operating income + depreciation & amortisation) are only computed when both
ingredients are reported.

**Consistency checks.** Assets must equal liabilities plus equity. SEC revenue and net income
are compared with Yahoo's figures (a second independent source). You should also spot-check a
few numbers against the actual annual report PDF: add them to `data/reference/manual_checks.csv`
and run `python scripts/run_module01.py --verify`.

## Setting up PostgreSQL on a Mac

```bash
brew install postgresql@16          # or install Postgres.app from postgresapp.com
brew services start postgresql@16
createdb finance_lab
```
Then set `DATABASE_URL=postgresql+psycopg2://<your-mac-username>@localhost:5432/finance_lab`
in `.env`. If you skip this, the pipeline uses a local SQLite file so you can start right away.

Useful queries once loaded (`psql finance_lab`):
```sql
SELECT ticker, COUNT(*), MIN(date), MAX(date) FROM stock_prices GROUP BY ticker;
SELECT c.ticker, f.fiscal_year, f.revenue/1e9 AS revenue_bn
FROM financial_statements f JOIN companies c USING (company_id) ORDER BY 1, 2;
SELECT * FROM data_quality_issues WHERE check_name = 'prices.outliers';
```

## Deliverables checklist
| Deliverable | Where |
|---|---|
| Python data collection scripts | `src/fil/data/`, `scripts/run_module01.py` |
| Clean historical market dataset | `data/processed/prices_clean.csv` + `stock_prices` table |
| Company financial dataset | `data/processed/financials_clean.csv` + `financial_statements` table |
| PostgreSQL database | built by the script from `sql/schema.sql` |
| SQL schema | `sql/schema.sql` |
| Data dictionary | `docs/data_dictionary.md` |
| Data quality report | `reports/data_quality_report.md` (generated) |

## Interview talking points
* "I flag outliers and classify them against market moves instead of deleting them, because
  deleting real crashes understates tail risk."
* "Every financial value carries its XBRL source tag, and I cross-check SEC against a second source."
* "The database is rebuilt from raw files in one command, so every result is reproducible."
