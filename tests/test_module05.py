import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_exports(workspace):
    res = subprocess.run([sys.executable, str(ROOT / "scripts/run_module05.py")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    ex = workspace / "data/exports"
    for name in ["dim_date", "dim_company", "dim_strategy", "fact_prices", "fact_portfolio_daily",
                 "fact_strategy_equity", "fact_var_daily", "fact_ratios", "fact_credit",
                 "fact_stress_portfolio", "reconciliation"]:
        assert (ex / f"{name}.csv").exists(), name
    # every strategy key used in fact tables exists in dim_strategy
    dim = set(pd.read_csv(ex / "dim_strategy.csv").strategy)
    used = set(pd.read_csv(ex / "fact_portfolio_daily.csv").strategy) | set(pd.read_csv(ex / "fact_strategy_equity.csv").strategy)
    assert used <= dim, used - dim
