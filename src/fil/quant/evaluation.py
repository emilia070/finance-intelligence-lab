"""Task 3.7: strategy comparison across periods and market environments."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fil import config
from fil.quant.backtest import BacktestResult

N = config.TRADING_DAYS


def returns_metrics(r: pd.Series, rf: pd.Series | float = 0.0) -> dict:
    r = r.dropna()
    if len(r) < 20:
        return {}
    rf = rf.reindex(r.index).ffill().fillna(0) if isinstance(rf, pd.Series) else rf
    ex = r - rf
    wealth = (1 + r).cumprod()
    dd = wealth / wealth.cummax() - 1
    ann = wealth.iloc[-1] ** (N / len(r)) - 1
    down = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    return {"cumulative_return": wealth.iloc[-1] - 1, "annualised_return": ann,
            "annualised_volatility": r.std() * np.sqrt(N),
            "sharpe": ex.mean() / ex.std() * np.sqrt(N) if ex.std() > 0 else np.nan,
            "sortino": ex.mean() / down * np.sqrt(N) if down > 0 else np.nan,
            "max_drawdown": dd.min(), "calmar": ann / abs(dd.min()) if dd.min() < 0 else np.nan}


def segment_performance(res: BacktestResult, start, end, rf) -> dict:
    r = res.returns.loc[start:end].iloc[1:]
    out = returns_metrics(r, rf)
    tr = res.trades[(res.trades.exit_date >= pd.Timestamp(start)) & (res.trades.exit_date <= pd.Timestamp(end))]
    tx = res.transactions[(res.transactions.date >= pd.Timestamp(start)) & (res.transactions.date <= pd.Timestamp(end))]
    eq = res.equity.loc[start:end]
    years = max(len(r) / N, 1e-9)
    gw, gl = tr.loc[tr.pnl > 0, "pnl"].sum(), -tr.loc[tr.pnl < 0, "pnl"].sum()
    out.update({"n_trades": len(tr), "win_rate": (tr.pnl > 0).mean() if len(tr) else np.nan,
                "profit_factor": gw / gl if gl > 0 else np.nan,
                "annual_turnover": (tx.quantity * tx.price).sum() / eq.mean() / years if len(eq) else np.nan,
                "costs_paid": float((tx.commission + tx.slippage_cost).sum())})
    return out


def market_regimes(market: pd.Series, vix: pd.Series | None = None) -> pd.DataFrame:
    """Bull/bear: S&P 500 above/below its 200-day moving average.
    Volatility: VIX above 25 = high volatility (fallback: 20-day realised vol > 25% annualised)."""
    trend = np.where(market > market.rolling(200).mean(), "bull", "bear")
    if vix is not None and vix.notna().sum() > 100:
        v = vix.reindex(market.index).ffill()
        vol = np.where(v > 25, "high_vol", "normal_vol")
    else:
        rv = market.pct_change().rolling(20).std() * np.sqrt(N)
        vol = np.where(rv > 0.25, "high_vol", "normal_vol")
    df = pd.DataFrame({"trend": trend, "volatility": vol}, index=market.index)
    return df[market.rolling(200).mean().notna()]


def regime_table(returns: pd.DataFrame, regimes: pd.DataFrame, rf) -> pd.DataFrame:
    rows = []
    for col in ("trend", "volatility"):
        for state, idx in regimes.groupby(col).groups.items():
            for s in returns.columns:
                r = returns[s].reindex(idx).dropna()
                m = returns_metrics(r, rf)
                if m:
                    rows.append({"regime_type": col, "regime": state, "strategy": s, "days": len(r),
                                 "annualised_return": m["annualised_return"], "sharpe": m["sharpe"],
                                 "annualised_volatility": m["annualised_volatility"]})
    return pd.DataFrame(rows)


def hac_test(strategy: pd.Series, benchmark: pd.Series, lags: int = 5) -> dict:
    """Is the mean daily return difference zero? Newey-West (HAC) standard errors
    account for autocorrelation and heteroskedasticity in daily returns."""
    d = (strategy - benchmark).dropna()
    if len(d) < 30:
        return {"mean_diff_annual": np.nan, "t_stat": np.nan, "p_value": np.nan}
    fit = sm.OLS(d.values, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"mean_diff_annual": float(fit.params[0] * N), "t_stat": float(fit.tvalues[0]),
            "p_value": float(fit.pvalues[0])}
