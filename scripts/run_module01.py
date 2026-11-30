"""Module 01 pipeline: download -> clean -> validate -> load database -> report.

Usage:
    python scripts/run_module01.py            # full run (downloads everything)
    python scripts/run_module01.py --offline  # rebuild from files in data/raw/
    python scripts/run_module01.py --verify   # compare against manual annual-report checks
"""
import argparse
import logging

import _bootstrap  # noqa: F401
import pandas as pd

from fil import config
from fil.data import cleaning, database, fred, prices, quality, sec

log = logging.getLogger("module01")


def verify_manual() -> None:
    checks = pd.read_csv(config.REFERENCE / "manual_checks.csv")
    if checks.empty:
        print("manual_checks.csv is empty: add rows from annual reports first.")
        return
    fin = pd.read_csv(config.DATA_PROCESSED / "financials_clean.csv")
    merged = checks.merge(fin, on=["ticker", "fiscal_year"], how="left")
    merged["pipeline_value"] = [r[r.field] if r.field in merged.columns else None
                                for _, r in merged.iterrows()]
    merged["diff_pct"] = (merged.pipeline_value - merged.annual_report_value).abs() / merged.annual_report_value.abs()
    print(merged[["ticker", "fiscal_year", "field", "annual_report_value", "pipeline_value", "diff_pct"]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        return verify_manual()

    all_tickers = config.tickers(include_pairs=True) + list(config.BENCHMARKS)
    equities = config.tickers(include_pairs=True)

    # ---- 1. Collect
    if args.offline:
        raw_px = prices.load_raw()
        macro = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in (config.DATA_RAW / "fred").glob("*.csv")])
        cik_map = {}
        fin_frames = []
        for t in equities:
            try:
                facts = sec.load_raw_facts(t)
            except FileNotFoundError:
                continue
            fin_frames.append(sec.extract_financials(t, facts, pd.Timestamp(config.START_DATE).year).assign(cik=facts.get("cik")))
        fin = pd.concat(fin_frames, ignore_index=True)
    else:
        log.info("Downloading prices for %d securities", len(all_tickers))
        raw_px = prices.download_all(all_tickers)
        log.info("Downloading FRED macro series")
        macro = fred.download_all()
        log.info("Downloading SEC EDGAR financial statements")
        fin = sec.download_all(equities)
    cik_map = fin.dropna(subset=["cik"]).groupby("ticker")["cik"].first().astype(int).to_dict()

    # ---- 2. Clean and validate
    actions = prices.corporate_actions(raw_px)
    clean_px, px_issues = cleaning.clean_prices(raw_px, actions)
    fin_missing = cleaning.financial_missing_report(fin)
    fin_consistency = cleaning.financial_consistency(fin)
    cross_px = cleaning.cross_source_prices(clean_px)
    try:
        cross_fin = pd.DataFrame() if args.offline else cleaning.cross_source_financials(fin, equities)
    except Exception as exc:  # second source is a check, not a dependency
        log.warning("Yahoo cross-check skipped: %s", exc)
        cross_fin = pd.DataFrame()

    # ---- 3. Save processed files
    clean_px.to_csv(config.DATA_PROCESSED / "prices_clean.csv", index=False)
    fin.to_csv(config.DATA_PROCESSED / "financials_clean.csv", index=False)
    macro.to_csv(config.DATA_PROCESSED / "macro_clean.csv", index=False)
    actions.to_csv(config.DATA_PROCESSED / "corporate_actions.csv", index=False)
    issues = quality.combine_issues(px_issues, fin_missing, fin_consistency)
    issues.to_csv(config.TABLES / "data_quality_issues.csv", index=False)
    if not cross_fin.empty:
        cross_fin.to_csv(config.TABLES / "cross_source_financials.csv", index=False)

    # ---- 4. Load database
    engine = database.get_engine()
    database.load_all(engine, database.companies_table(cik_map), clean_px, fin, macro, actions, issues)
    log.info("Database ready at %s", engine.url.render_as_string(hide_password=True))

    # ---- 5. Report
    quality.write_report(clean_px, fin, macro, px_issues, fin_missing, fin_consistency, cross_fin, cross_px)
    log.info("Data quality report written to reports/data_quality_report.md")


if __name__ == "__main__":
    main()
