"""Module 05: write the Power BI data model (CSV star schema) to data/exports/.
Usage: python scripts/run_module05.py  (after Modules 01-04)"""
import _bootstrap  # noqa: F401

from fil.dashboard.exports import export_all

if __name__ == "__main__":
    export_all()
