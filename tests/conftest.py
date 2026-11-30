"""Builds one synthetic workspace for the whole test session.

FIL_WORK_DIR redirects every output (data, reports, excel, SQLite DB) into a
temporary folder, so tests never touch your real data.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

WORK = Path(tempfile.mkdtemp(prefix="fil_test_"))
os.environ["FIL_WORK_DIR"] = str(WORK)
os.environ["DATABASE_URL"] = f"sqlite:///{WORK / 'test.sqlite'}"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fil import config  # noqa: E402
from synthetic_fixture import make_raw  # noqa: E402


@pytest.fixture(scope="session")
def workspace():
    make_raw(WORK, config.tickers(include_pairs=True), list(config.BENCHMARKS), list(config.FRED_SERIES))
    env = dict(os.environ)
    res = subprocess.run([sys.executable, str(ROOT / "scripts/run_module01.py"), "--offline"],
                         env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    return WORK
