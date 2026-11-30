# Module 02: Portfolio Management & Optimisation (walkthrough)

**Goal:** answer the question a BlackRock portfolio manager asks every day: *given these 15
stocks, how much of each should we hold, and what could happen to the money?*

Run it with `python scripts/run_module02.py` after Module 01.

## The building blocks (`src/fil/portfolio/`)

| File | What it does | Plan task |
|---|---|---|
| `metrics.py` | Return, risk and performance metrics, each with its formula in the docstring | 2.1 |
| `optimisation.py` | Equal weight, minimum variance, maximum Sharpe, constraint checks, efficient frontier | 2.3-2.5 |
| `montecarlo.py` | 10,000 simulated years starting from EUR 100m | 2.6 |
| `rebalancing.py` | Trades needed to get back to target weights, after costs | 2.7 |
| `evaluation.py` | Fair comparison of the three portfolios on identical periods | completion criteria |

## Concepts in plain language

**Returns.** Daily return = today's price / yesterday's price - 1. *Annualised* return is the
compound growth rate per year (CAGR), not the average daily return x 252, because losses and
gains compound.

**Volatility** is the standard deviation of returns: how much returns typically swing. We
annualise it by multiplying daily volatility by sqrt(252), because variance (not volatility)
grows linearly with time.

**Beta** measures how much a stock moves with the S&P 500. Tesla has a high beta; Coca-Cola a low one.

**Maximum drawdown** is the worst fall from a previous peak: the pain an investor actually felt.

**Historical VaR (95%)**: sort all daily returns; the 5th worst percentile is the loss you
exceeded on only 5% of days.

**Sharpe ratio** = (return - risk-free rate) / volatility. How much extra return you earned per
unit of risk. **Sortino** only counts downside volatility (investors don't mind upside
surprises). **Calmar** = annual return / max drawdown.

**Correlation and diversification.** Portfolio variance is w'Σw. With many assets, the
covariances between assets matter far more than each asset's own volatility. Two banks
(JPM, GS) move together, so holding both diversifies less than holding a bank and a
healthcare stock. The heatmap shows this visually.

**The three portfolios.**
* *A, Equal weight*: 1/15 = 6.67% each. No estimation needed, so no estimation error.
* *B, Minimum variance*: the lowest-risk mix. Only needs the covariance matrix, which is
  estimated far more reliably than expected returns.
* *C, Maximum Sharpe*: the best return per unit of risk *if* historical average returns
  continue. Very sensitive to those estimates.

**Constraints** (Task 2.4) stop the optimiser from putting everything into last year's winner:
2% to 15% per stock, max 35% per sector, long-only, fully invested. `check_constraints()` prints
a pass/fail table for each portfolio so you can prove it.

**Efficient frontier.** For every target return, find the lowest-risk portfolio that achieves
it. The line traced out is the frontier. Anything below it is a worse deal.

**Monte Carlo.** We simulate 10,000 possible years of daily returns using the historical
means and covariances, and watch EUR 100m grow or shrink. We repeat it with fat-tailed
(Student-t) returns because real markets crash more often than a normal distribution
predicts. Read the 5th percentile as "a bad year, 1 in 20".

**Rebalancing.** Prices move, so weights drift away from targets. The algorithm computes the
current weights, the deviation from target, the trades, the commission and slippage costs,
and the weights after trading. A threshold option (e.g. only trade if a weight drifts more
than 2 points) avoids paying costs for tiny drifts.

**Why the walk-forward test matters.** Weights optimised on 2019-2025 data and then tested on
2019-2025 data look brilliant because the optimiser already knew the answer (look-ahead bias).
The walk-forward test re-optimises every quarter using only the previous 3 years, then holds
the weights for the next quarter, paying transaction costs. That is how a real fund would
have experienced it. Optimised portfolios often lose much of their in-sample edge, and equal
weight is notoriously hard to beat. Your report should say which portfolio wins on which
objective (return, risk, drawdown), not crown one winner.

## Outputs
* `reports/portfolio_research_report.md`: auto-filled report; add your interpretation where it says **[Your analysis]**
* `excel/module02_portfolio_model.xlsx`: live Excel model (edit the yellow weight cells)
* `reports/figures/`: heatmap, frontier, Monte Carlo, walk-forward growth
* `data/processed/m02_*.csv`: feeds for Power BI
* `portfolio_weights` table in the database

## Interview talking points
* "I used Ledoit-Wolf shrinkage in the walk-forward test because the sample covariance is noisy."
* "I compared in-sample and out-of-sample results to show estimation error, which is why
  constrained or simpler portfolios often win in practice."
* "My Monte Carlo assumptions are explicit: i.i.d. returns, historical means, normal vs t tails, EUR-hedged."
