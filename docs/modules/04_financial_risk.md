# Module 04: Financial Risk & Credit Analysis (walkthrough)

**Goal:** measure how much money the portfolios could lose, how healthy the companies are,
how likely they are to default, and what happens in a recession: the core of a JPMorgan
risk role. Run with `python scripts/run_module04.py` after Modules 01 and 02.

## Files (`src/fil/risk/`)
| File | Role | Task |
|---|---|---|
| `market.py` | Historical, parametric and Monte Carlo VaR; CVaR; volatility, beta, drawdown, tracking error; VaR backtesting (Kupiec, Christoffersen, Basel zones) | 4.1 |
| `ratios.py` | 12 financial ratios for 10 non-financial companies | 4.2 |
| `credit.py` | Labelled PD model, Merton market-implied PD, illustrative scorecard | 4.3 |
| `ecl.py` | ECL = PD x LGD x EAD, portfolio totals, sensitivity grid | 4.4 |
| `stress.py` | Base / Adverse / Severe scenarios | 4.5 |

## Market risk in plain language

**Value at Risk (VaR)** answers: "On a normal bad day, how much could we lose?" A 99% one-day
VaR of 2.5% on EUR 100m means: on 99 days out of 100, we expect to lose less than EUR 2.5m.
* *Historical VaR*: look at what actually happened (the 1% worst days in history).
* *Parametric VaR*: assume returns are normally distributed and use mean and standard deviation.
  Simple, but underestimates crashes ("fat tails").
* *Monte Carlo VaR*: simulate 100,000 days from the fitted distribution of all 15 stocks.

**CVaR (Expected Shortfall)** answers: "When we *do* have one of those 1% days, how bad is it
on average?" Regulators (Basel FRTB) moved from VaR to Expected Shortfall because VaR says
nothing about the size of losses beyond it.

**Tracking error** is the volatility of the difference between the portfolio and the S&P 500.

**Validating VaR (backtesting).** Each day we forecast VaR using only the previous 250 days,
then check whether the next day's loss exceeded it (an "exception"). At 99% we expect about
2.5 exceptions per 250 days.
* *Kupiec test*: are there too many or too few exceptions?
* *Christoffersen test*: do exceptions cluster together (a sign the model reacts too slowly to
  volatility changes)?
* *Basel traffic light*: 0-4 exceptions in 250 days = green, 5-9 = yellow, 10+ = red.

## Corporate analysis
Banks and asset managers are excluded because ratios like the current ratio or net
debt/EBITDA don't make sense for them (customer deposits are their raw material, not debt in
the usual sense). Each ratio's meaning is in `RATIO_NOTES` in `ratios.py`. Always compare with
the industry: Walmart's 3% operating margin is healthy for a retailer, terrible for software.
Watch for negative equity from share buybacks, which makes ROE and debt-to-equity meaningless.

## Credit risk: three approaches, kept separate on purpose
The plan says: *if default labels are unavailable, do not manufacture them.* None of our
companies has defaulted, so:

1. **Logistic PD model on real labels.** Trained on the public Taiwanese Bankruptcy Prediction
   dataset (UCI, 6,819 firms, real bankruptcy outcomes). This is where ROC-AUC, precision,
   recall, F1, Brier score and the calibration curve are computed. Because only ~3% of firms
   default, accuracy is useless (predicting "no default" for everyone is 97% accurate), so we
   focus on AUC, recall and calibration. No oversampling is used, so predicted PDs stay realistic.
2. **Merton model (market-implied PD).** Treats a company's equity as an option on its assets.
   If the market value of assets falls below the debt, the company defaults. The *distance to
   default* says how many standard deviations of asset value separate the firm from that
   point. Needs no default labels, only market cap, debt and volatility.
3. **Illustrative scorecard.** Points for interest coverage, leverage, liquidity and
   profitability. Useful for ranking, explicitly labelled as expert judgement.

## Expected Credit Loss
ECL = PD (chance of default) x LGD (share of exposure lost if default happens) x EAD (amount
owed at default). Example: 0.5% x 45% x EUR 10m = EUR 22,500. The loan book here is an
*illustrative assumption* (EUR 10m to each company, LGD 45% = the Basel foundation-IRB value for
senior unsecured loans); PDs come from the Merton model, floored at the Basel minimum of 0.03%.
`excel/module04_risk_and_ecl.xlsx` is a live calculator: change any PD, LGD or EAD, or the global
multipliers, and ECL updates.

**How IFRS 9 differs from this simple formula**
| Simple ECL here | IFRS 9 |
|---|---|
| One-year PD for every exposure | Stage 1: 12-month ECL; Stage 2 (significant increase in credit risk) and Stage 3 (credit-impaired): lifetime ECL |
| Single scenario | Probability-weighted, forward-looking macro scenarios |
| Constant EAD | EAD follows repayment and drawdown schedules (credit conversion factors for undrawn lines) |
| No discounting | Cash shortfalls discounted at the effective interest rate |
| PD from one model | Point-in-time PD term structures, often adjusted from through-the-cycle ratings |

## Stress testing
The three scenarios come from the plan. How shocks travel to outcomes:
* **Equity shock -> portfolio**: each stock falls by its beta x market shock, plus its measured
  sensitivity to changes in the 10-year Treasury yield.
* **Volatility**: in Adverse/Severe, risk is measured with the covariance from historical
  stress days (VIX 20-30 and VIX above 30), like Basel's "stressed VaR". Correlations rise in
  crises, so diversification weakens exactly when you need it.
* **Revenue and costs -> cash flow**: revenue changes while half of costs are fixed (operating
  leverage), so profits fall faster than sales.
* **Rates -> interest expense**: debt reprices at the scenario rate (conservative assumption).
* **Debt sustainability**: flagged if interest coverage drops below 3x or net debt/EBITDA rises above 3x.
* **Credit losses**: lower equity value and higher volatility shrink the distance to default,
  raising PDs and ECL.

All assumptions are constants at the top of `stress.py`, so you can change and re-run them.

## Interview talking points
* "I backtested VaR with Kupiec and Christoffersen tests rather than just reporting a number."
* "I refused to invent default labels: the PD model uses a real labelled dataset, and the
  US companies are assessed with a structural Merton model and a clearly labelled scorecard."
* "My stress test links macro shocks to P&L, cash flow, leverage and expected credit loss."
