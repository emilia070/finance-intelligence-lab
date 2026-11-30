# Research Hypotheses (Module 03, Task 3.1)

All three hypotheses are tested with the same protocol: parameters are chosen on the
in-sample period only, and the final verdict uses the untouched holdout period
(`HOLDOUT_START` in `src/fil/config.py`, default 1 July 2024), after transaction costs
(5 bps commission + 5 bps slippage) and with one-day execution lag.

---

## H1: Momentum

**Statement.** Stocks with strong recent performance continue to outperform over the
following weeks, so a trend-following rule earns better risk-adjusted returns than buy-and-hold.

**Economic intuition.** Investors under-react to news (anchoring, slow diffusion of
information), and later herding and institutional flows extend trends. Momentum is one of the
most documented anomalies (Jegadeesh & Titman, 1993), though it suffers sharp crashes at
market turning points.

**Mathematical assumptions.** Returns are positively autocorrelated at the 1-12 month horizon:
Corr(r_{t-k..t}, r_{t..t+h}) > 0. Trends persist long enough to cover trading costs.

**Variables.** 20/50/100-day momentum `P_t / P_{t-n} - 1`; relative strength vs the S&P 500;
50- and 200-day simple moving averages.

**Rule.** Enter long when MA(50) > MA(200); exit when MA(50) <= MA(200). Each stock gets 1/15 of
capital while in an uptrend, otherwise that slice is in cash.

**Expected relationship.** Similar or lower returns than buy-and-hold, but higher Sharpe and
smaller drawdowns (it steps aside in prolonged declines).

**Testing methodology.** Per-stock comparison with buy-and-hold; portfolio comparison with
equal-weight buy-and-hold and the S&P 500; Newey-West t-test on daily return differences;
performance split by bull/bear and high/low volatility regimes.

**Rejected if** the holdout Sharpe ratio is not higher than equal-weight buy-and-hold, **or** the
maximum drawdown is not smaller, **or** the improvement disappears after costs.

---

## H2: Mean reversion

**Statement.** Stocks that fall unusually far below their short-term average subsequently
rebound towards it.

**Economic intuition.** Short-term overreaction, liquidity-driven selling and market-maker
inventory effects push prices temporarily away from fair value (Lehmann, 1990; Lo & MacKinlay, 1990).

**Mathematical assumptions.** Over short horizons, price deviations from a rolling mean are
stationary and negatively autocorrelated. The rolling mean and standard deviation are
reasonable local estimates of "normal" price.

**Variables.** Rolling mean `mu_t`, rolling standard deviation `sigma_t` (10 or 20 days),
z-score `Z_t = (P_t - mu_t) / sigma_t`.

**Rule.** Enter long when Z < entry threshold (tested: -1.5, -2.0, -2.5). Exit when Z >= 0,
or a stop-loss of 5% / 10% below entry is hit, or after 20 days (time stop).

**Expected relationship.** Positive average return per trade and a win rate above 50%.

**Testing methodology.** Threshold grid on in-sample data; best combination by Sharpe;
evaluated once on the holdout, compared with benchmarks, regime analysis, HAC t-test.

**Rejected if** the holdout win rate is <= 50% **or** the profit factor is <= 1 after costs **or**
the chosen parameters perform much worse out of sample than in sample (overfitting).

---

## H3: Statistical arbitrage (pairs trading)

**Statement.** Some economically linked stocks (KO/PEP, V/MA, JPM/GS, GS/MS, GOOGL/META,
LLY/JNJ, MSFT/AAPL) share a long-run price equilibrium; deviations from it are temporary and
can be traded.

**Economic intuition.** Firms with the same customers, costs and regulation are exposed to
the same shocks, so their valuations should not drift apart permanently. Deviations come from
temporary, firm-specific flows.

**Mathematical assumptions.** Each log price is non-stationary I(1), but a linear combination
`log(A) - alpha - beta * log(B)` is stationary I(0): the pair is **cointegrated**.
High correlation of returns is *not* sufficient and is reported only for comparison.

**Variables.** Log prices, OLS hedge ratio beta, spread, spread z-score, half-life of mean reversion.

**Rule.** Using formation-period (in-sample) estimates: short the spread when z > 2, long when
z < -2, close when |z| < 0.5, stop-loss when |z| > 4 (then wait for |z| < 2 before re-entering).
Positions are sized so that the long and short legs offset (market-neutral by construction).

**Testing methodology.** ADF on each log price, Engle-Granger cointegration test (p < 0.05) on
the formation period; only pairs that pass are traded in the holdout.

**Rejected if** no pair is cointegrated in-sample, **or** the traded pairs lose money after
costs in the holdout, **or** the spread stops mean-reverting out of sample (relationship breaks down).

---

## Machine learning (supporting analysis)

Logistic regression, random forest and XGBoost predict whether the next 5-day return is
positive. Success requires a holdout ROC-AUC meaningfully above 0.5, calibrated probabilities,
and a trading rule that still earns more than equal-weight buy-and-hold after costs.
Daily stock direction is close to a coin flip, so an AUC of 0.52-0.55 is already notable
and a negative result is the most likely outcome.
