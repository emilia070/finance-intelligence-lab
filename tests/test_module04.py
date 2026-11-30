import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fil.risk import ecl as ECL
from fil.risk import market as MR
from fil.risk.credit import merton_naive_pd

ROOT = Path(__file__).resolve().parents[1]


def test_var_cvar_normal():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 200_000))
    assert abs(MR.historical_var(r, 0.99) - 0.02326) < 0.0005
    assert abs(MR.parametric_cvar(r, 0.975) - 0.02338) < 0.0005
    assert MR.historical_cvar(r, 0.99) > MR.historical_var(r, 0.99)


def test_kupiec_accepts_correct_rate():
    exc = pd.Series([1] * 10 + [0] * 990)
    assert MR.kupiec_pof(exc, 0.99)["kupiec_p"] > 0.5


def test_ecl_formula():
    book = pd.DataFrame({"obligor": ["x"], "pd": [0.02], "lgd": [0.45], "ead": [1e6]})
    _, tot = ECL.portfolio_ecl(book)
    assert np.isclose(tot["total_ecl"], 9000)


def test_merton_pd_monotonic():
    a = merton_naive_pd(100, 50, 0.3, 0.05)["pd_merton"]
    b = merton_naive_pd(100, 150, 0.3, 0.05)["pd_merton"]
    assert b > a


def test_module04_pipeline(workspace):
    res = subprocess.run([sys.executable, str(ROOT / "scripts/run_module04.py")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    assert (workspace / "excel/module04_risk_and_ecl.xlsx").exists()
    st = pd.read_csv(workspace / "data/processed/m04_stress_portfolio.csv")
    assert set(st.scenario) == {"Base", "Adverse", "Severe"}
