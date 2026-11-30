"""Task 2.7: portfolio rebalancing with transaction costs.

Steps: (1) target weights, (2) actual weights from holdings x prices,
(3) deviations, (4) trades needed, (5) costs = commission + slippage on the
traded notional, (6) post-rebalancing weights.

Costs are paid from the portfolio, so the investable value after trading is
V - costs. The function iterates twice so targets are applied to the
post-cost value and the books balance exactly.
A drift threshold (e.g. 2 percentage points) avoids paying costs for tiny deviations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fil import config


def rebalance(shares: pd.Series, prices: pd.Series, target: pd.Series, cash: float = 0.0,
              commission_bps: float = config.COMMISSION_BPS, slippage_bps: float = config.SLIPPAGE_BPS,
              threshold: float = 0.0) -> tuple[pd.DataFrame, dict]:
    tickers = target.index
    shares, prices = shares.reindex(tickers).fillna(0.0), prices.reindex(tickers)
    value = shares * prices
    total = value.sum() + cash
    actual = value / total
    deviation = actual - target
    needs = deviation.abs() > threshold
    cost_rate = (commission_bps + slippage_bps) / 1e4

    investable = total
    for _ in range(5):  # fixed point: targets applied to the value left after costs
        desired_value = np.where(needs, target * investable, value)
        trade_value = desired_value - value
        costs = np.abs(trade_value).sum() * cost_rate
        investable = total - costs
    trade_shares = trade_value / prices
    new_shares = shares + trade_shares
    new_value = new_shares * prices
    residual_cash = total - costs - new_value.sum()
    post_total = new_value.sum() + residual_cash
    table = pd.DataFrame({
        "price": prices, "shares_before": shares, "value_before": value,
        "target_weight": target, "actual_weight": actual, "deviation": deviation,
        "rebalance": needs, "trade_shares": trade_shares, "trade_value": trade_value,
        "side": np.where(trade_value > 0, "BUY", np.where(trade_value < 0, "SELL", "-")),
        "cost": np.abs(trade_value) * cost_rate, "shares_after": new_shares,
        "post_weight": new_value / post_total,
    })
    summary = {"value_before": total, "transaction_costs": costs, "value_after": post_total,
               "turnover": np.abs(trade_value).sum() / total, "residual_cash": residual_cash,
               "max_abs_deviation_after": float((table.post_weight - target).abs().max())}
    return table, summary
