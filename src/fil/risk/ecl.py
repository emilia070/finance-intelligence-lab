"""Task 4.4: Expected Credit Loss, ECL = PD x LGD x EAD.

This is the simplified 12-month expected-loss formula. IFRS 9 differs in key ways
(see docs/modules/04_financial_risk.md):
  * Stage 1 (performing): 12-month ECL; Stage 2 (significant increase in credit
    risk): LIFETIME ECL; Stage 3 (credit-impaired): lifetime ECL, interest on net amount.
  * PDs must be point-in-time and forward-looking, probability-weighted over
    several macro scenarios.
  * Lifetime ECL sums marginal PDs x LGD x EAD per period, discounted at the
    effective interest rate; EAD follows the amortisation and drawdown profile.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def expected_credit_loss(pd_: float | np.ndarray, lgd: float | np.ndarray, ead: float | np.ndarray):
    return np.asarray(pd_) * np.asarray(lgd) * np.asarray(ead)


def portfolio_ecl(book: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """book needs columns: obligor, pd, lgd, ead."""
    b = book.copy()
    b["ecl"] = expected_credit_loss(b["pd"], b["lgd"], b["ead"])
    b["ecl_pct_of_ead"] = b["ecl"] / b["ead"]
    total = {"total_ead": b.ead.sum(), "total_ecl": b.ecl.sum(),
             "ecl_rate": b.ecl.sum() / b.ead.sum(), "ead_weighted_pd": (b.pd * b.ead).sum() / b.ead.sum()}
    return b, total


def sensitivity_grid(book: pd.DataFrame, pd_multipliers=(0.5, 1, 2, 3, 5),
                     lgd_levels=(0.25, 0.45, 0.65, 0.85)) -> pd.DataFrame:
    """Portfolio ECL when every PD is scaled and LGD is set to each level."""
    grid = pd.DataFrame(index=[f"PD x{m:g}" for m in pd_multipliers],
                        columns=[f"LGD {l:.0%}" for l in lgd_levels], dtype=float)
    for m in pd_multipliers:
        for l in lgd_levels:
            grid.loc[f"PD x{m:g}", f"LGD {l:.0%}"] = float(
                expected_credit_loss(np.minimum(book.pd * m, 1), l, book.ead).sum())
    return grid
