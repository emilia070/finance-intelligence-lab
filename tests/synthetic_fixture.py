"""SYNTHETIC TEST FIXTURE. Used only by the automated tests.

Generates fake raw files with the same *shape* as the real Yahoo / SEC / FRED
downloads so the full pipeline can be tested without internet access. None of
these numbers are real and they are never written to the real data folders.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def make_raw(work: Path, tickers: list[str], benchmarks: list[str], fred_ids: list[str],
             start: str = "2019-01-01", end: str = "2025-11-28", seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    market = rng.normal(0.0004, 0.011, n)
    (work / "data/raw/prices").mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(tickers + benchmarks):
        beta = 0.6 + (i % 5) * 0.2
        r = beta * market + rng.normal(0.0001, 0.012, n)
        if t.startswith("^") or t == "URTH":
            r = market + rng.normal(0, 0.002, n)
        if t == tickers[0]:
            r[500] = -0.18  # an idiosyncratic shock the cleaner must flag, not delete
        adj = 100 * np.exp(np.cumsum(r))
        close = adj * np.linspace(0.93, 1.0, n)  # dividend factor
        df = pd.DataFrame({
            "date": dates, "open": close * (1 + rng.normal(0, 0.003, n)),
            "close": close, "adjusted_close": adj, "volume": rng.integers(1e6, 5e7, n),
            "dividends": 0.0, "stock_splits": 0.0, "ticker": t})
        df["high"] = df[["open", "close"]].max(axis=1) * 1.005
        df["low"] = df[["open", "close"]].min(axis=1) * 0.995
        if t == tickers[2]:
            df.loc[900, "stock_splits"] = 4.0  # adjusted split: no jump in prices
        if t == tickers[1]:
            df = df.drop(index=[300])          # a missing trading day
            df = pd.concat([df, df.iloc[[10]]])  # a duplicate row
        if t.startswith("^"):
            df["volume"] = 0
        df.to_csv(work / f"data/raw/prices/{t.replace('^', 'IDX_')}.csv", index=False)

    (work / "data/raw/fred").mkdir(parents=True, exist_ok=True)
    for sid in fred_ids:
        base = {"DGS3MO": 2.5, "VIXCLS": 18}.get(sid, 3.0)
        vals = base + np.cumsum(rng.normal(0, 0.02, n))
        pd.DataFrame({"date": dates, "indicator": sid, "value": vals}).to_csv(
            work / f"data/raw/fred/{sid}.csv", index=False)

    (work / "data/raw/sec").mkdir(parents=True, exist_ok=True)
    for k, t in enumerate(tickers):
        facts = {"cik": 1000 + k, "facts": {"us-gaap": {}}}
        g = facts["facts"]["us-gaap"]

        def add(tag, values, duration=True):
            rows = []
            for y, v in values.items():
                row = {"end": f"{y}-12-31", "val": float(v), "form": "10-K",
                       "filed": f"{y + 1}-02-15", "accn": f"000-{y}", "fy": y, "fp": "FY"}
                if duration:
                    row["start"] = f"{y}-01-01"
                rows.append(row)
            g[tag] = {"units": {"USD": rows}}

        years = range(2018, 2025)
        rev = {y: 1e10 * (1.08 ** (y - 2018)) * (1 + k / 10) for y in years}
        add("Revenues", rev)
        add("CostOfRevenue", {y: v * 0.55 for y, v in rev.items()})
        add("OperatingIncomeLoss", {y: v * 0.25 for y, v in rev.items()})
        add("NetIncomeLoss", {y: v * 0.18 for y, v in rev.items()})
        add("DepreciationDepletionAndAmortization", {y: v * 0.05 for y, v in rev.items()})
        add("InterestExpense", {y: v * 0.01 for y, v in rev.items()})
        add("NetCashProvidedByUsedInOperatingActivities", {y: v * 0.28 for y, v in rev.items()})
        add("PaymentsToAcquirePropertyPlantAndEquipment", {y: v * 0.07 for y, v in rev.items()})
        assets = {y: v * 1.6 for y, v in rev.items()}
        add("Assets", assets, False)
        add("Liabilities", {y: v * 0.6 for y, v in assets.items()}, False)
        add("StockholdersEquity", {y: v * 0.4 for y, v in assets.items()}, False)
        add("LiabilitiesAndStockholdersEquity", assets, False)
        add("AssetsCurrent", {y: v * 0.35 for y, v in assets.items()}, False)
        add("LiabilitiesCurrent", {y: v * 0.2 for y, v in assets.items()}, False)
        add("CashAndCashEquivalentsAtCarryingValue", {y: v * 0.1 for y, v in assets.items()}, False)
        add("AccountsReceivableNetCurrent", {y: v * 0.08 for y, v in assets.items()}, False)
        add("InventoryNet", {y: v * 0.05 for y, v in assets.items()}, False)
        add("LongTermDebt", {y: v * 0.2 for y, v in assets.items()}, False)
        g["WeightedAverageNumberOfDilutedSharesOutstanding"] = {"units": {"shares": [
            {"start": f"{y}-01-01", "end": f"{y}-12-31", "val": 1e9 * (1 + k / 5), "form": "10-K",
             "filed": f"{y + 1}-02-15", "accn": f"000-{y}"} for y in years]}}
        (work / f"data/raw/sec/{t}_companyfacts.json").write_text(json.dumps(facts))
