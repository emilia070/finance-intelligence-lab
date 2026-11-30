import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fil import config
from fil.portfolio import metrics as M
from fil.portfolio import optimisation as O
from fil.portfolio import rebalancing as R

ROOT = Path(__file__).resolve().parents[1]


def test_metric_formulas():
    r = pd.Series([0.1, -0.05, 0.02])
    assert np.isclose((1 + r).prod() - 1, M.cumulative_returns(r).iloc[-1])
    assert np.isclose(M.max_drawdown(r), -0.05)


def test_optimisers_respect_constraints():
    rng = np.random.default_rng(1)
    tick = config.tickers()
    rets = pd.DataFrame(rng.normal(0.0005, 0.01, (800, len(tick))), columns=tick)
    rets["NVDA"] += 0.002  # make one asset attractive so the caps bind
    mu, cov = O.estimate_inputs(rets)
    sectors = config.sector_map()
    for w in (O.min_variance(cov, sectors), O.max_sharpe(mu, cov, 0.02, sectors)):
        assert O.check_constraints(w, sectors)["satisfied"].all()
    ms = O.max_sharpe(mu, cov, 0.02, sectors)
    assert np.isclose(ms["NVDA"], config.MAX_WEIGHT, atol=1e-4)


def test_rebalance_balances_books():
    target = pd.Series({"A": 0.5, "B": 0.5})
    table, s = R.rebalance(pd.Series({"A": 10.0, "B": 0.0}), pd.Series({"A": 10.0, "B": 5.0}), target)
    assert np.isclose(s["value_after"], s["value_before"] - s["transaction_costs"])
    assert np.allclose(table.post_weight, 0.5, atol=1e-6)


def test_module02_pipeline(workspace):
    res = subprocess.run([sys.executable, str(ROOT / "scripts/run_module02.py")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    assert (workspace / "excel/module02_portfolio_model.xlsx").exists()
    assert (workspace / "reports/figures/m02_efficient_frontier.png").exists()
    fr = pd.read_csv(workspace / "data/processed/m02_efficient_frontier.csv")
    assert len(fr) >= 100
