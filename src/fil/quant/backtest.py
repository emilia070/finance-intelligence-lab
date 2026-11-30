"""Task 3.6: an independent, transparent backtesting engine.

How it works (daily loop):
  1. A strategy supplies TARGET WEIGHTS per day, decided with information up to
     that day's close (signals[t]).
  2. To avoid look-ahead bias, targets decided at t are executed at the close
     of t+1 (`execution_lag=1`).
  3. Position sizing: target weight x current equity, subject to the exposure
     constraints (max weight per asset, max gross exposure).
  4. Buys fill at price x (1 + slippage), sells at price x (1 - slippage);
     commission is charged on traded notional. Both are paid from cash.
  5. Positions are only traded when the target changes or a weight drifts more
     than `rebalance_threshold` from target, which keeps turnover realistic.
  6. Equity = cash + sum(shares x price) every day.

Prices are Adjusted Close (total return), so dividends are treated as reinvested.
Short positions are allowed when the strategy asks for negative weights (pairs).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fil import config

N = config.TRADING_DAYS


@dataclass
class BacktestConfig:
    initial_capital: float = 1_000_000.0
    commission_bps: float = config.COMMISSION_BPS
    slippage_bps: float = config.SLIPPAGE_BPS
    max_weight: float = 1.0            # per-asset absolute weight cap
    max_gross_exposure: float = 1.0    # sum of |weights|
    rebalance_threshold: float = 0.02  # drift tolerance before re-trading an unchanged signal
    execution_lag: int = 1


@dataclass
class BacktestResult:
    equity: pd.Series
    cash: pd.Series
    positions: pd.DataFrame
    weights: pd.DataFrame
    transactions: pd.DataFrame
    trades: pd.DataFrame               # closed round trips
    config: BacktestConfig = field(repr=False, default=None)

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().fillna(0.0)


def _apply_exposure_limits(w: pd.Series, cfg: BacktestConfig) -> pd.Series:
    w = w.clip(-cfg.max_weight, cfg.max_weight)
    gross = w.abs().sum()
    if gross > cfg.max_gross_exposure:
        w = w * cfg.max_gross_exposure / gross
    return w


def run_backtest(prices: pd.DataFrame, target_weights: pd.DataFrame,
                 cfg: BacktestConfig = BacktestConfig()) -> BacktestResult:
    prices = prices.loc[target_weights.index[0]:, target_weights.columns].ffill()
    targets = target_weights.reindex(prices.index).ffill().fillna(0.0).shift(cfg.execution_lag).fillna(0.0)
    tickers = list(prices.columns)
    shares = pd.Series(0.0, index=tickers)
    avg_cost = pd.Series(0.0, index=tickers)
    cash = cfg.initial_capital
    slip, comm = cfg.slippage_bps / 1e4, cfg.commission_bps / 1e4
    eq_hist, cash_hist, pos_hist, w_hist, txns, trades = [], [], [], [], [], []
    prev_target = pd.Series(0.0, index=tickers)

    for date, px in prices.iterrows():
        valid = px.notna()
        equity = cash + float((shares * px.fillna(0)).sum())
        target = _apply_exposure_limits(targets.loc[date].where(valid, 0.0), cfg)
        current_w = (shares * px.fillna(0)) / equity if equity > 0 else shares * 0
        changed = (target - prev_target).abs() > 1e-9
        drifted = (target - current_w).abs() > cfg.rebalance_threshold
        to_trade = (changed | drifted) & valid
        for t in [x for x in tickers if to_trade[x]]:
            desired_shares = target[t] * equity / px[t]
            delta = desired_shares - shares[t]
            if abs(delta * px[t]) < 1.0:
                continue
            side = "BUY" if delta > 0 else "SELL"
            fill = px[t] * (1 + slip) if delta > 0 else px[t] * (1 - slip)
            notional = abs(delta) * fill
            commission = notional * comm
            cash -= delta * fill + commission
            # round-trip bookkeeping (average cost; a trade closes when the position returns to 0 or flips)
            old = shares[t]
            new = old + delta
            if old == 0 or np.sign(old) == np.sign(delta):         # opening / adding
                avg_cost[t] = (avg_cost[t] * abs(old) + fill * abs(delta)) / abs(new) if new != 0 else 0
            else:                                                  # reducing / closing / flipping
                closed = min(abs(delta), abs(old))
                pnl = closed * (fill - avg_cost[t]) * np.sign(old) - commission * closed / abs(delta)
                trades.append({"ticker": t, "exit_date": date, "quantity": closed * np.sign(old),
                               "entry_price": avg_cost[t], "exit_price": fill, "pnl": pnl})
                if np.sign(new) != np.sign(old) and new != 0:      # flipped: new position at fill
                    avg_cost[t] = fill
                elif new == 0:
                    avg_cost[t] = 0.0
            shares[t] = new
            txns.append({"date": date, "ticker": t, "side": side, "quantity": abs(delta),
                         "price": fill, "commission": commission,
                         "slippage_cost": abs(delta) * px[t] * slip})
        prev_target = target
        equity = cash + float((shares * px.fillna(0)).sum())
        eq_hist.append(equity)
        cash_hist.append(cash)
        pos_hist.append(shares.copy())
        w_hist.append((shares * px.fillna(0)) / equity)

    idx = prices.index
    return BacktestResult(
        equity=pd.Series(eq_hist, index=idx, name="equity"),
        cash=pd.Series(cash_hist, index=idx, name="cash"),
        positions=pd.DataFrame(pos_hist, index=idx),
        weights=pd.DataFrame(w_hist, index=idx),
        transactions=pd.DataFrame(txns, columns=["date", "ticker", "side", "quantity", "price",
                                                 "commission", "slippage_cost"]),
        trades=pd.DataFrame(trades, columns=["ticker", "exit_date", "quantity", "entry_price",
                                             "exit_price", "pnl"]),
        config=cfg)


def performance(res: BacktestResult, rf_daily: pd.Series | float = 0.0) -> dict:
    r = res.returns.iloc[1:]
    eq = res.equity
    years = len(r) / N
    rf = rf_daily.reindex(r.index).ffill().fillna(0) if isinstance(rf_daily, pd.Series) else rf_daily
    ex = r - rf
    downside = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    dd = eq / eq.cummax() - 1
    tr = res.trades
    gross_win, gross_loss = tr.loc[tr.pnl > 0, "pnl"].sum(), -tr.loc[tr.pnl < 0, "pnl"].sum()
    traded = (res.transactions.quantity * res.transactions.price).sum() if not res.transactions.empty else 0.0
    ann_ret = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan
    return {
        "cumulative_return": eq.iloc[-1] / eq.iloc[0] - 1,
        "annualised_return": ann_ret,
        "annualised_volatility": r.std() * np.sqrt(N),
        "sharpe": ex.mean() / ex.std() * np.sqrt(N) if ex.std() > 0 else np.nan,
        "sortino": ex.mean() / downside * np.sqrt(N) if downside > 0 else np.nan,
        "max_drawdown": dd.min(),
        "calmar": ann_ret / abs(dd.min()) if dd.min() < 0 else np.nan,
        "n_trades": len(tr),
        "win_rate": (tr.pnl > 0).mean() if len(tr) else np.nan,
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else np.nan,
        "annual_turnover": traded / eq.mean() / years if years > 0 else np.nan,
        "total_costs": float(res.transactions[["commission", "slippage_cost"]].sum().sum()) if not res.transactions.empty else 0.0,
        "avg_gross_exposure": float(res.weights.abs().sum(axis=1).mean()),
    }
