-- =====================================================================
-- Finance Intelligence Lab: financial database schema (Task 1.5)
-- Target: PostgreSQL 14+. Written in portable SQL so the same file also
-- runs on SQLite for quick local testing.
-- Column names are lower_snake_case (Postgres folds unquoted names to
-- lower case). Mapping to the plan: Company_ID -> company_id, etc.
-- =====================================================================

DROP VIEW IF EXISTS v_prices_with_company;
DROP TABLE IF EXISTS model_outputs;
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS portfolio_weights;
DROP TABLE IF EXISTS data_quality_issues;
DROP TABLE IF EXISTS corporate_actions;
DROP TABLE IF EXISTS economic_indicators;
DROP TABLE IF EXISTS indicator_catalog;
DROP TABLE IF EXISTS financial_statements;
DROP TABLE IF EXISTS stock_prices;
DROP TABLE IF EXISTS companies;

-- ---------------------------------------------------------------------
-- Core tables required by the plan
-- ---------------------------------------------------------------------
CREATE TABLE companies (
    company_id      INTEGER       PRIMARY KEY,
    company_name    VARCHAR(120)  NOT NULL,
    ticker          VARCHAR(12)   NOT NULL UNIQUE,
    sector          VARCHAR(60)   NOT NULL,
    industry        VARCHAR(80),
    security_type   VARCHAR(20)   NOT NULL DEFAULT 'equity',   -- equity | index | etf
    in_core_universe BOOLEAN      NOT NULL DEFAULT TRUE,
    cik             INTEGER                                     -- SEC identifier
);

CREATE TABLE stock_prices (
    date            DATE          NOT NULL,
    ticker          VARCHAR(12)   NOT NULL REFERENCES companies(ticker),
    open            DOUBLE PRECISION,
    high            DOUBLE PRECISION,
    low             DOUBLE PRECISION,
    close           DOUBLE PRECISION,       -- split-adjusted
    adjusted_close  DOUBLE PRECISION,       -- split + dividend adjusted
    volume          BIGINT,
    outlier_flag    BOOLEAN       NOT NULL DEFAULT FALSE,
    ohlc_flag       BOOLEAN       NOT NULL DEFAULT FALSE,
    PRIMARY KEY (ticker, date)
);
CREATE INDEX idx_prices_date ON stock_prices(date);

CREATE TABLE financial_statements (
    company_id          INTEGER  NOT NULL REFERENCES companies(company_id),
    reporting_period    DATE     NOT NULL,     -- fiscal year end date
    fiscal_year         INTEGER  NOT NULL,
    revenue             DOUBLE PRECISION,
    cost_of_revenue     DOUBLE PRECISION,
    gross_profit        DOUBLE PRECISION,
    ebit                DOUBLE PRECISION,      -- operating income
    depreciation_amortization DOUBLE PRECISION,
    ebitda              DOUBLE PRECISION,      -- derived: ebit + D&A
    interest_expense    DOUBLE PRECISION,
    net_income          DOUBLE PRECISION,
    total_assets        DOUBLE PRECISION,
    current_assets      DOUBLE PRECISION,
    cash                DOUBLE PRECISION,
    short_term_investments DOUBLE PRECISION,
    receivables         DOUBLE PRECISION,
    inventory           DOUBLE PRECISION,
    total_liabilities   DOUBLE PRECISION,
    current_liabilities DOUBLE PRECISION,
    total_debt          DOUBLE PRECISION,      -- derived, excludes leases
    equity              DOUBLE PRECISION,      -- attributable to parent
    operating_cash_flow DOUBLE PRECISION,
    capital_expenditure DOUBLE PRECISION,
    free_cash_flow      DOUBLE PRECISION,
    diluted_shares      DOUBLE PRECISION,      -- weighted average diluted shares
    source              VARCHAR(40) NOT NULL DEFAULT 'SEC EDGAR XBRL companyfacts',
    PRIMARY KEY (company_id, reporting_period)
);

CREATE TABLE indicator_catalog (
    indicator       VARCHAR(20)   PRIMARY KEY,   -- FRED series id
    description     VARCHAR(200)  NOT NULL,
    source          VARCHAR(40)   NOT NULL DEFAULT 'FRED'
);

CREATE TABLE economic_indicators (
    date            DATE          NOT NULL,
    indicator       VARCHAR(20)   NOT NULL REFERENCES indicator_catalog(indicator),
    value           DOUBLE PRECISION,
    PRIMARY KEY (indicator, date)
);

-- ---------------------------------------------------------------------
-- Supporting tables
-- ---------------------------------------------------------------------
CREATE TABLE corporate_actions (
    date            DATE          NOT NULL,
    ticker          VARCHAR(12)   NOT NULL REFERENCES companies(ticker),
    dividends       DOUBLE PRECISION,
    stock_splits    DOUBLE PRECISION,
    PRIMARY KEY (ticker, date)
);

CREATE TABLE data_quality_issues (
    issue_id        INTEGER       PRIMARY KEY,
    check_name      VARCHAR(60)   NOT NULL,
    ticker          VARCHAR(12),
    date            DATE,
    issue           VARCHAR(80)   NOT NULL,
    detail          VARCHAR(400)
);

CREATE TABLE portfolio_weights (
    as_of_date      DATE          NOT NULL,
    strategy        VARCHAR(40)   NOT NULL,   -- equal_weight | min_variance | max_sharpe ...
    ticker          VARCHAR(12)   NOT NULL REFERENCES companies(ticker),
    weight          DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (as_of_date, strategy, ticker)
);

CREATE TABLE transactions (
    transaction_id  INTEGER       PRIMARY KEY,
    date            DATE          NOT NULL,
    strategy        VARCHAR(40)   NOT NULL,
    ticker          VARCHAR(12)   NOT NULL,
    side            VARCHAR(4)    NOT NULL,   -- BUY | SELL
    quantity        DOUBLE PRECISION NOT NULL,
    price           DOUBLE PRECISION NOT NULL,
    commission      DOUBLE PRECISION NOT NULL,
    slippage_cost   DOUBLE PRECISION NOT NULL
);

CREATE TABLE model_outputs (
    run_date        DATE          NOT NULL,
    module          VARCHAR(10)   NOT NULL,   -- M02 | M03 | M04
    model           VARCHAR(60)   NOT NULL,
    entity          VARCHAR(40)   NOT NULL,   -- ticker, strategy or portfolio name
    metric          VARCHAR(60)   NOT NULL,
    value           DOUBLE PRECISION,
    PRIMARY KEY (run_date, module, model, entity, metric)
);

-- ---------------------------------------------------------------------
-- Convenience view used by later modules and Power BI
-- ---------------------------------------------------------------------
CREATE VIEW v_prices_with_company AS
SELECT p.date, p.ticker, c.company_name, c.sector, c.security_type,
       p.close, p.adjusted_close, p.volume, p.outlier_flag
FROM stock_prices p
JOIN companies c ON c.ticker = p.ticker;
