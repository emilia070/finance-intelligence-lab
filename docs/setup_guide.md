# Setup Guide (Mac, beginner friendly)

You only do this once. Open the **Terminal** app (Cmd + Space, type "Terminal").

## 1. Install the tools
```bash
# Homebrew: the Mac package manager (skip if `brew --version` already works)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

brew install python@3.12 git libomp      # libomp is needed by XGBoost on macOS
brew install postgresql@16               # optional: the pipeline falls back to SQLite without it
brew services start postgresql@16
createdb finance_lab
```

## 2. Get the project onto your Mac
Copy the `finance-intelligence-lab` folder somewhere easy, e.g. `~/Projects/`. Then:
```bash
cd ~/Projects/finance-intelligence-lab
python3.12 -m venv .venv              # a private Python just for this project
source .venv/bin/activate             # do this every time you open a new Terminal
pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Configure
```bash
cp .env.example .env
open -e .env                          # opens it in TextEdit
```
* `SEC_USER_AGENT`: your name and email, e.g. `"Jane Doe jane@example.com"`. The SEC requires it.
* `DATABASE_URL`: `postgresql+psycopg2://<your-mac-username>@localhost:5432/finance_lab`
  (find your username with `whoami`). Delete the line to use SQLite instead.

`.env` is listed in `.gitignore`, so it will never be uploaded to GitHub.

## 4. Run
```bash
python scripts/run_module01.py        # downloads data and builds the database (~3-5 min)
python scripts/run_module02.py        # portfolios (~1 min)
python scripts/run_module03.py        # trading research + ML (~5 min)
python scripts/run_module04.py        # risk (~1 min)
python scripts/run_module05.py        # Power BI exports
# or all at once:
python scripts/run_all.py
pytest                                # optional: run the automated tests
```
Re-running Module 01 later refreshes the data to the latest trading day.

## 5. Explore
* Reports: `reports/*.md` (open in VS Code and press Cmd+Shift+V for a preview)
* Charts: `reports/figures/`
* Excel models: `excel/`
* Notebook: `jupyter notebook notebooks/walkthrough.ipynb`
* Database: `psql finance_lab`, then `\dt` to list tables

## Troubleshooting
| Problem | Fix |
|---|---|
| `RuntimeError: Set SEC_USER_AGENT` | Edit `.env` (step 3) |
| `XGBoostError ... libomp` | `brew install libomp` |
| yfinance returns empty data / rate limit | Wait a few minutes and re-run; `pip install -U yfinance` |
| `psycopg2 OperationalError` | Check Postgres is running (`brew services list`) and the URL in `.env` |
| UCI download fails in Module 04 | Download dataset 572 from archive.ics.uci.edu, put `data.csv` in `data/raw/credit/` |
