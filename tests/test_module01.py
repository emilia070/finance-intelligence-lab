import pandas as pd

from fil import config
from fil.data import database


def test_database_tables_populated(workspace):
    eng = database.get_engine()
    comps = database.read_companies(eng)
    assert len(comps) == len(config.UNIVERSE) + len(config.PAIR_EXTRAS) + len(config.BENCHMARKS)
    px = database.read_prices(eng)
    assert set(config.tickers()).issubset(px.columns)
    fin = database.read_financials(eng)
    assert fin["ebitda"].notna().all() and fin["total_debt"].notna().all()
    assert not database.read_macro(eng).empty


def test_duplicates_removed_and_missing_detected(workspace):
    issues = pd.read_csv(workspace / "reports/tables/data_quality_issues.csv")
    t = config.tickers()[1]
    assert ((issues.ticker == t) & (issues.issue == "duplicate_removed")).any()
    assert ((issues.ticker == t) & (issues.issue == "missing_trading_day")).any()


def test_outlier_flagged_not_deleted(workspace):
    px = pd.read_csv(workspace / "data/processed/prices_clean.csv", parse_dates=["date"])
    t = config.tickers()[0]
    g = px[px.ticker == t]
    assert g["outlier_flag"].any()          # flagged
    assert len(g) > 1500                    # nothing deleted


def test_split_check(workspace):
    issues = pd.read_csv(workspace / "reports/tables/data_quality_issues.csv")
    assert (issues.issue == "split_adjusted_ok").any()


def test_report_written(workspace):
    assert (workspace / "reports/data_quality_report.md").exists()
