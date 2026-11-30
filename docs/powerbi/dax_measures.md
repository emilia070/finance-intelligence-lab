# Power BI DAX Measures (Module 05)

Create a table called **_Measures** (Home > Enter data > empty table) and add these measures
to it. Each measure lists the Python function it must reconcile with.
Format percentages with the % button; EUR values with a custom format `€#,0,,"m"` for millions.

> Most portfolio measures assume **one strategy** is selected. Set the strategy slicer to
> *Single select* on pages that show cards.

## 1. Portfolio performance (table `fact_portfolio_daily`)

```DAX
Portfolio Value (EUR) =
VAR LastDate = MAX ( fact_portfolio_daily[date] )
RETURN CALCULATE ( SUM ( fact_portfolio_daily[value_eur] ), fact_portfolio_daily[date] = LastDate )
-- Python: data/exports/fact_portfolio_daily.csv value_eur (walk-forward, EUR 100m start)

Period Return =
PRODUCTX ( fact_portfolio_daily, 1 + fact_portfolio_daily[daily_return] ) - 1
-- Python: evaluation.performance_table -> cumulative_return

Trading Days = COUNTROWS ( fact_portfolio_daily )

Annualised Return =
VAR n = [Trading Days]
RETURN IF ( n > 0, ( 1 + [Period Return] ) ^ ( 252 / n ) - 1 )
-- Python: metrics.annualised_return  (geometric, 252 days)

Annualised Volatility =
STDEV.S ( fact_portfolio_daily[daily_return] ) * SQRT ( 252 )
-- Python: metrics.annualised_volatility

Sharpe Ratio =
VAR AvgEx = AVERAGEX ( fact_portfolio_daily, fact_portfolio_daily[daily_return] - fact_portfolio_daily[rf_daily] )
VAR SdEx  = STDEVX.S ( fact_portfolio_daily, fact_portfolio_daily[daily_return] - fact_portfolio_daily[rf_daily] )
RETURN DIVIDE ( AvgEx, SdEx ) * SQRT ( 252 )
-- Python: metrics.sharpe_ratio (excess over 3m T-bill)

Sortino Ratio =
VAR AvgEx = AVERAGEX ( fact_portfolio_daily, fact_portfolio_daily[daily_return] - fact_portfolio_daily[rf_daily] )
VAR DownDev = SQRT ( AVERAGEX ( fact_portfolio_daily,
                 VAR e = fact_portfolio_daily[daily_return] - fact_portfolio_daily[rf_daily]
                 RETURN IF ( e < 0, e ^ 2, 0 ) ) )
RETURN DIVIDE ( AvgEx, DownDev ) * SQRT ( 252 )
-- Python: metrics.sortino_ratio

Max Drawdown =
VAR t = ADDCOLUMNS ( SUMMARIZE ( fact_portfolio_daily, fact_portfolio_daily[date] ),
                     "@V", CALCULATE ( SUM ( fact_portfolio_daily[value_eur] ) ) )
VAR t2 = ADDCOLUMNS ( t, "@Peak",
            VAR d = fact_portfolio_daily[date]
            RETURN MAXX ( FILTER ( t, fact_portfolio_daily[date] <= d ), [@V] ) )
RETURN MINX ( t2, DIVIDE ( [@V], [@Peak] ) - 1 )
-- Python: metrics.max_drawdown (recomputed for whatever dates are selected)

Calmar Ratio = DIVIDE ( [Annualised Return], ABS ( [Max Drawdown] ) )
```

## 2. Allocation and correlation

```DAX
Weight = SUM ( fact_portfolio_weights[weight] )
-- Python: data/processed/m02_weights.csv

-- Sector weights need no extra measure: put dim_company[sector] on the axis with [Weight].

Average Correlation = AVERAGE ( fact_correlation[correlation] )

Monte Carlo P(Loss) =
DIVIDE (
    CALCULATE ( COUNTROWS ( fact_monte_carlo_values ), fact_monte_carlo_values[terminal_value_eur] < 100000000 ),
    COUNTROWS ( fact_monte_carlo_values ) )
-- Python: montecarlo.summarise -> prob_negative_return

MC 5th Percentile = PERCENTILE.INC ( fact_monte_carlo_values[terminal_value_eur], 0.05 )
MC Median        = MEDIAN ( fact_monte_carlo_values[terminal_value_eur] )
MC 95th Percentile = PERCENTILE.INC ( fact_monte_carlo_values[terminal_value_eur], 0.95 )
```

## 3. Quantitative research

```DAX
Strategy Growth of 1 =
VAR LastDate = MAX ( fact_strategy_equity[date] )
RETURN CALCULATE ( SUM ( fact_strategy_equity[equity_index] ), fact_strategy_equity[date] = LastDate )

Holdout Sharpe =
CALCULATE ( SUM ( fact_strategy_metrics[sharpe] ), fact_strategy_metrics[period] = "holdout" )
-- Python: reports/tables/m03_strategy_comparison.csv

Holdout Annual Return =
CALCULATE ( SUM ( fact_strategy_metrics[annualised_return] ), fact_strategy_metrics[period] = "holdout" )

Holdout Max Drawdown =
CALCULATE ( SUM ( fact_strategy_metrics[max_drawdown] ), fact_strategy_metrics[period] = "holdout" )

Win Rate = CALCULATE ( SUM ( fact_strategy_metrics[win_rate] ), fact_strategy_metrics[period] = "holdout" )
Profit Factor = CALCULATE ( SUM ( fact_strategy_metrics[profit_factor] ), fact_strategy_metrics[period] = "holdout" )
Annual Turnover = CALCULATE ( SUM ( fact_strategy_metrics[annual_turnover] ), fact_strategy_metrics[period] = "holdout" )
```

## 4. Financial risk

```DAX
-- Headline figures straight from the Python risk model (exact reconciliation)
VaR 99 Historical = CALCULATE ( SUM ( fact_risk_summary[value] ), fact_risk_summary[metric] = "hist_var_99" )
VaR 95 Historical = CALCULATE ( SUM ( fact_risk_summary[value] ), fact_risk_summary[metric] = "hist_var_95" )
VaR 99 Parametric = CALCULATE ( SUM ( fact_risk_summary[value] ), fact_risk_summary[metric] = "param_var_99" )
VaR 99 Monte Carlo = CALCULATE ( SUM ( fact_risk_summary[value] ), fact_risk_summary[metric] = "mc_var_99" )
CVaR 99 Historical = CALCULATE ( SUM ( fact_risk_summary[value] ), fact_risk_summary[metric] = "hist_cvar_99" )
Tracking Error = CALCULATE ( SUM ( fact_risk_summary[value] ), fact_risk_summary[metric] = "tracking_error" )
VaR 99 (EUR) = [VaR 99 Historical] * 100000000

-- Date-sensitive VaR recomputed from the backtest returns (filter confidence = 0.99)
VaR 99 Selected Dates =
- CALCULATE ( PERCENTILE.INC ( fact_var_daily[return], 0.01 ), fact_var_daily[confidence] = 0.99 )

VaR Exceptions =
CALCULATE ( COUNTROWS ( fact_var_daily ), fact_var_daily[hist_exception] = TRUE () )

Expected Exceptions =
CALCULATE ( COUNTROWS ( fact_var_daily ) ) * ( 1 - SELECTEDVALUE ( fact_var_daily[confidence] ) )

-- Credit
Total EAD = SUM ( fact_credit[ead] )
Total ECL = SUM ( fact_credit[ecl] )
-- Python: data/processed/m04_ecl_by_obligor.csv (sum of ecl)
ECL Rate = DIVIDE ( [Total ECL], [Total EAD] )
Average Merton PD = AVERAGE ( fact_credit[pd_used] )

-- What-if ECL: create two What-if parameters (Modeling > New parameter > Numeric range):
--   'PD Multiplier'  0.5 to 5, step 0.5, default 1
--   'LGD'            0.1 to 1,  step 0.05, default 0.45
ECL What-If =
SUMX ( fact_credit,
       MIN ( fact_credit[pd_used] * 'PD Multiplier'[PD Multiplier Value], 1 )
     * 'LGD'[LGD Value] * fact_credit[ead] )

-- Stress testing
Stress P&L (EUR) = SUM ( fact_stress_portfolio[portfolio_pnl] )
Stress Return = SUM ( fact_stress_portfolio[portfolio_return] )
Stress VaR 99 (EUR) = SUM ( fact_stress_portfolio[param_var_99_1d_eur] )
Stressed ECL = SUM ( fact_stress_credit[ecl] )
Companies Failing Debt Test =
CALCULATE ( DISTINCTCOUNT ( fact_stress_corporate[ticker] ), fact_stress_corporate[debt_sustainable] = FALSE () )
```

## 5. Company analysis

```DAX
Revenue (USD bn) = DIVIDE ( SUM ( fact_financials[revenue] ), 1e9 )
Net Income (USD bn) = DIVIDE ( SUM ( fact_financials[net_income] ), 1e9 )
Total Debt (USD bn) = DIVIDE ( SUM ( fact_financials[total_debt] ), 1e9 )
Operating Margin = AVERAGE ( fact_ratios[operating_margin] )
Net Debt to EBITDA = AVERAGE ( fact_ratios[net_debt_to_ebitda] )
Interest Coverage = AVERAGE ( fact_ratios[interest_coverage] )
ROE = AVERAGE ( fact_ratios[roe] )
Current Ratio = AVERAGE ( fact_ratios[current_ratio] )

Revenue YoY Growth =
VAR fy = MAX ( fact_financials[fiscal_year] )
VAR cur = CALCULATE ( SUM ( fact_financials[revenue] ), fact_financials[fiscal_year] = fy )
VAR prev = CALCULATE ( SUM ( fact_financials[revenue] ), fact_financials[fiscal_year] = fy - 1 )
RETURN DIVIDE ( cur - prev, prev )
```
Ratio averages are only meaningful for a single company or a single year; on multi-company
visuals, put `ticker` on the axis so each bar is one company.
