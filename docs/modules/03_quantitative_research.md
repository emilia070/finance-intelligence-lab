# Module 03: Quantitative Research & Algorithmic Trading (walkthrough)

**Goal:** test trading ideas the way a Citadel researcher would: state a hypothesis, decide
in advance what would prove it wrong, test it honestly, and accept the answer, even if the
answer is "it doesn't work".

Run with `python scripts/run_module03.py` (takes a few minutes because of the ML tuning).
Read [`docs/research_hypotheses.md`](../research_hypotheses.md) first.

## The most important idea: in-sample vs holdout

If you try 100 strategy variations on the same data, one will look great by pure luck. That
is *overfitting*. To avoid fooling ourselves, the data is split in two:

```
2019 ─────────── in-sample ─────────── 30 Jun 2024 │ 1 Jul 2024 ── holdout ── today
  choose thresholds, pairs, ML hyperparameters      │  evaluate ONCE, change nothing
```

Every choice (which z-score threshold, which pairs, which ML model) is made using only the
left side. The right side is opened once at the end.

## Files (`src/fil/quant/`)

| File | Role | Task |
|---|---|---|
| `signals.py` | Momentum (20/50/100-day, relative strength, MA 50/200 rule) and mean-reversion z-score rules | 3.2, 3.3 |
| `pairs.py` | Cointegration tests and pair-trading signals | 3.4 |
| `ml.py` | Feature engineering, purged time-series CV, three models, expanding-window predictions | 3.5 |
| `backtest.py` | The independent backtesting engine | 3.6 |
| `evaluation.py` | Period/regime comparison and significance tests | 3.7 |

## How the backtester works

Think of it as a simulated brokerage account:
1. Each day the strategy says what weight it *wants* in each stock.
2. The engine waits **one day** before trading (you can't trade on today's close using
   today's close: that would be look-ahead bias).
3. It converts weights to shares using current equity (position sizing), caps exposures, buys
   at a slightly worse price (slippage) and pays commission. Cash goes down when buying, up when selling.
4. Every day: equity = cash + value of all positions.
5. It logs every transaction and every completed round trip, which gives win rate and profit factor.

Metrics: cumulative and annualised return, Sharpe, Sortino, max drawdown, win rate (share of
profitable round trips), profit factor (gross profits / gross losses; >1 = profitable),
turnover (how many times per year the portfolio is traded over; high turnover = high costs).

## The strategies in plain language

**Momentum (H1).** "Trends continue." When the 50-day average price is above the 200-day
average (a "golden cross"), hold the stock; when it falls below, sell. It usually lags at
turning points but avoids long bear markets.

**Mean reversion (H2).** "Overreactions reverse." The z-score says how many standard deviations
today's price is from its recent average. At Z = -2 the stock is unusually cheap versus its
recent past, so buy, and sell when it gets back to average. Stop-loss (sell if down 5-10%)
and a time stop (20 days) protect against stocks that are falling for a real reason.

**Statistical arbitrage (H3).** Coca-Cola and Pepsi sell similar products to the same
customers, so their prices should not drift apart forever. *Cointegration* tests exactly this:
is the gap (spread) between the two log prices stable over time? If yes, buy the cheap one and
short the expensive one when the gap is unusually wide, and close when it normalises. Two
stocks can be 90% correlated day to day and still not be cointegrated, which is why we test
both and only trade pairs that pass.

**Machine learning.** Three models guess whether each stock rises over the next 5 days from
12 features (recent returns, momentum, volatility, volume, moving averages, market moves).
Extra care:
* *Purged* cross-validation: because each label covers 5 future days, a 5-day gap is left
  between training and validation data so answers don't leak.
* *Expanding window*: in the holdout, models are re-trained every quarter on all past data, as
  a real fund would do.
* *Calibration*: when the model says 60%, does the stock actually rise 60% of the time?
* *Costs*: the signal is turned into a trading strategy and tested with and without costs.
  Many "predictive" models die here because they trade too often.

Honest expectation: an AUC of 0.50-0.55. Stock direction over 5 days is close to a coin flip,
and saying so clearly is a strength in an interview, not a weakness.

## Outputs
* `reports/quant_research_report.md` (fill in **[Your analysis]**)
* `reports/tables/m03_*.csv`: per-stock momentum, mean-reversion grid, cointegration tests,
  ML metrics and calibration, strategy comparison, regime analysis, significance tests
* `reports/figures/m03_*.png`: holdout equity curves and ML calibration
* `data/processed/m03_equity_curves.csv` and `m03_transactions.csv` for Power BI

## Interview talking points
* "All parameters were chosen in-sample; the holdout was evaluated once."
* "Signals are executed with a one-day lag, with 10 bps round costs per trade."
* "I used Engle-Granger cointegration, not correlation, to select pairs."
* "I used purged expanding-window CV because overlapping 5-day labels leak information."
