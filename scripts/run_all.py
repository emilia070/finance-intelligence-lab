"""Run the whole platform end to end: Modules 01 -> 05.
Usage: python scripts/run_all.py [--offline]
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    extra = ["--offline"] if "--offline" in sys.argv else []
    for i in range(1, 6):
        args = [sys.executable, str(HERE / f"run_module0{i}.py")] + (extra if i == 1 else [])
        print(f"\n===== Module 0{i} =====", flush=True)
        if subprocess.run(args).returncode != 0:
            sys.exit(f"Module 0{i} failed: fix the error above and re-run.")
    print("\nAll modules complete. Reports are in reports/, Power BI files in data/exports/.")
