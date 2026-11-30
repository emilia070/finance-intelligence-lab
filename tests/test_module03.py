import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fil.quant import backtest as BT
from fil.quant import pairs as PR
from fil.quant import signals as SG

ROOT = Path(__file__).resolve().parents[1]


def test_backtest_accounting_and_lag():
    idx = pd.bdate_range("2024-01-01", periods=6)
    px = pd.DataFrame({"A": [100, 110, 121, 121, 110, 110.0]}, index=idx)
    w = pd.DataFrame({"A": [1, 1, 1, 0, 0, 0.0]}, index=idx)
    res = BT.run_backtest(px, w, BT.BacktestConfig(initial_capital=1000, commission_bps=0, slippage_bps=0))
    # signal on day 0 executes at day 1 close (110); exit signal day 3 executes day 4 (110)
    assert res.transactions.iloc[0].price == 110
    assert np.isclose(res.equity.iloc[-1], 1000)          # bought 110, sold 110
    assert len(res.trades) == 1


def test_costs_reduce_equity():
    idx = pd.bdate_range("2024-01-01", periods=4)
    px = pd.DataFrame({"A": [100.0] * 4}, index=idx)
    w = pd.DataFrame({"A": [1, 0, 1, 0.0]}, index=idx)
    res = BT.run_backtest(px, w, BT.BacktestConfig(initial_capital=1000))
    assert res.equity.iloc[-1] < 1000


def test_mean_reversion_state_machine():
    idx = pd.bdate_range("2024-01-01", periods=60)
    p = pd.Series(100 + np.sin(np.arange(60) / 3) * 5, index=idx).to_frame("A")
    w = SG.mean_reversion_weights(p, window=10, entry_z=-1.0)
    assert set(np.unique(w.values)) <= {0.0, 1.0}


def test_cointegration_detects_constructed_pair():
    rng = np.random.default_rng(0)
    b = np.exp(np.cumsum(rng.normal(0, 0.01, 1000)) + 4)
    a = np.exp(0.8 * np.log(b) + rng.normal(0, 0.01, 1000))
    px = pd.DataFrame({"A": a, "B": b}, index=pd.bdate_range("2020-01-01", periods=1000))
    st = PR.analyse_pair(px, "A", "B")
    assert st["cointegrated_5pct"] and abs(st["hedge_ratio"] - 0.8) < 0.05


def test_module03_pipeline(workspace):
    res = subprocess.run([sys.executable, str(ROOT / "scripts/run_module03.py")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    comp = pd.read_csv(workspace / "reports/tables/m03_strategy_comparison.csv")
    assert {"holdout", "in_sample"}.issubset(set(comp.period))
