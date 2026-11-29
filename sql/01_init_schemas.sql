CREATE SCHEMA IF NOT EXISTS silver;
CREATE SCHEMA IF NOT EXISTS gold;
CREATE SCHEMA IF NOT EXISTS semantic;
CREATE SCHEMA IF NOT EXISTS ops;

-- ========================
-- SILVER: 정제·개체매칭 로그
-- ========================
CREATE TABLE IF NOT EXISTS silver.corp_master (
    corp_code TEXT PRIMARY KEY,
    stock_code TEXT,
    corp_name TEXT NOT NULL,
    corp_name_norm TEXT NOT NULL,
    corp_cls TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS silver.entity_match_log (
    rcept_no TEXT NOT NULL,
    raw_name TEXT NOT NULL,
    norm_name TEXT NOT NULL,
    matched_id TEXT NOT NULL,
    entity_type TEXT NOT NULL CHECK (entity_type IN ('Company', 'UnlistedEntity')),
    match_stage TEXT NOT NULL CHECK (
        match_stage IN ('EXACT', 'NORMALIZED', 'CROSS_ALIAS', 'MANUAL_REVIEW', 'UNLISTED_FALLBACK')
    ),
    confidence NUMERIC(4, 3) NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    PRIMARY KEY (rcept_no, raw_name)
);

CREATE TABLE IF NOT EXISTS silver.disclosure_clean (
    rcept_no TEXT PRIMARY KEY,
    corp_code TEXT NOT NULL,
    disclosed_date DATE NOT NULL,
    report_nm TEXT NOT NULL,
    event_code TEXT NOT NULL,
    is_correction BOOLEAN NOT NULL DEFAULT FALSE,
    origin_rcept_no TEXT,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- ========================
-- GOLD: Star Schema (Point-in-Time)
-- ========================
CREATE TABLE IF NOT EXISTS gold.dim_entity (
    entity_id TEXT PRIMARY KEY,
    entity_type TEXT NOT NULL CHECK (entity_type IN ('Company', 'UnlistedEntity')),
    stock_code TEXT,
    entity_name TEXT NOT NULL,
    market TEXT,
    is_delisted BOOLEAN NOT NULL DEFAULT FALSE
);

-- 평문 생년월은 Silver에서 즉시 폐기하고 HMAC-SHA256 해시 키만 저장
CREATE TABLE IF NOT EXISTS gold.dim_person (
    person_key TEXT PRIMARY KEY,
    masked_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gold.dim_event_type (
    event_code TEXT PRIMARY KEY,
    category TEXT NOT NULL CHECK (category IN ('DISTRESSED', 'GOVERNANCE', 'FINANCING', 'POSITIVE')),
    horizon TEXT NOT NULL CHECK (horizon IN ('SHORT', 'LONG')),
    default_direction TEXT NOT NULL CHECK (default_direction IN ('SELL_AVOID', 'BUY_CANDIDATE')),
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gold.dim_calendar (
    trade_date DATE PRIMARY KEY,
    is_open BOOLEAN NOT NULL DEFAULT TRUE,
    next_trade_date DATE
);

CREATE TABLE IF NOT EXISTS gold.fact_equity_holding (
    holding_id TEXT PRIMARY KEY,
    holder_entity_id TEXT NOT NULL REFERENCES gold.dim_entity(entity_id),
    target_entity_id TEXT NOT NULL REFERENCES gold.dim_entity(entity_id),
    stake_pct NUMERIC(6, 2) NOT NULL CHECK (stake_pct >= 0 AND stake_pct <= 100),
    relation_type TEXT NOT NULL,
    rcept_no TEXT NOT NULL,
    match_stage TEXT NOT NULL,
    valid_from DATE NOT NULL,
    valid_to DATE,
    CHECK (valid_to IS NULL OR valid_to >= valid_from)
);

CREATE INDEX IF NOT EXISTS idx_holding_pit
    ON gold.fact_equity_holding (target_entity_id, valid_from, valid_to);

CREATE TABLE IF NOT EXISTS gold.fact_executive_tenure (
    person_key TEXT NOT NULL REFERENCES gold.dim_person(person_key),
    entity_id TEXT NOT NULL REFERENCES gold.dim_entity(entity_id),
    role_title TEXT,
    is_registered BOOLEAN,
    rcept_no TEXT NOT NULL,
    valid_from DATE NOT NULL,
    valid_to DATE,
    CHECK (valid_to IS NULL OR valid_to >= valid_from),
    PRIMARY KEY (person_key, entity_id, rcept_no)
);

CREATE TABLE IF NOT EXISTS gold.fact_disclosure_event (
    rcept_no TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL REFERENCES gold.dim_entity(entity_id),
    event_code TEXT NOT NULL REFERENCES gold.dim_event_type(event_code),
    disclosed_date DATE NOT NULL,
    report_nm TEXT NOT NULL,
    metric_value NUMERIC,
    details JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS gold.fact_daily_price (
    entity_id TEXT NOT NULL REFERENCES gold.dim_entity(entity_id),
    trade_date DATE NOT NULL,
    raw_close NUMERIC(14, 2) NOT NULL,
    adj_close NUMERIC(14, 4) NOT NULL,
    volume BIGINT NOT NULL,
    daily_ret_pct NUMERIC(8, 4),
    is_lower_limit_locked BOOLEAN NOT NULL DEFAULT FALSE,
    is_tradable BOOLEAN NOT NULL,
    price_anomaly_flag BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (entity_id, trade_date)
);

CREATE TABLE IF NOT EXISTS gold.fact_market_index (
    index_code TEXT NOT NULL,
    trade_date DATE NOT NULL,
    close_val NUMERIC(12, 4) NOT NULL,
    daily_ret_pct NUMERIC(8, 4),
    PRIMARY KEY (index_code, trade_date)
);

CREATE TABLE IF NOT EXISTS gold.fact_event_car (
    rcept_no TEXT NOT NULL REFERENCES gold.fact_disclosure_event(rcept_no),
    target_entity_id TEXT NOT NULL REFERENCES gold.dim_entity(entity_id),
    relation_hop SMALLINT NOT NULL CHECK (relation_hop >= 0),
    entry_trade_date DATE NOT NULL,
    deferral_days SMALLINT NOT NULL DEFAULT 0,
    car_5d_pct NUMERIC(8, 4),
    car_20d_pct NUMERIC(8, 4),
    car_60d_pct NUMERIC(8, 4),
    car_120d_pct NUMERIC(8, 4),
    avoided_loss_20d_pctp NUMERIC(8, 4),
    net_ret_after_cost_pct NUMERIC(8, 4),
    PRIMARY KEY (rcept_no, target_entity_id)
);

-- ========================
-- OPS: 에이전트 알림·승인·가상투자
-- ========================
CREATE TABLE IF NOT EXISTS ops.signal_alert (
    signal_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    signal_date DATE NOT NULL,
    target_entity_id TEXT NOT NULL,
    source_rcept_no TEXT NOT NULL,
    rule_id TEXT NOT NULL,
    horizon TEXT NOT NULL CHECK (horizon IN ('SHORT', 'LONG')),
    direction TEXT NOT NULL CHECK (direction IN ('SELL_AVOID', 'BUY_CANDIDATE')),
    relation_path TEXT NOT NULL,
    match_stage TEXT NOT NULL,
    sample_count INT NOT NULL,
    hist_mean_car_pct NUMERIC(8, 4),
    draft_summary TEXT NOT NULL,
    factcheck_passed BOOLEAN NOT NULL,
    priority_score NUMERIC(5, 2) NOT NULL DEFAULT 1.00
);

CREATE TABLE IF NOT EXISTS ops.hitl_decision (
    signal_id TEXT PRIMARY KEY REFERENCES ops.signal_alert(signal_id),
    decision TEXT NOT NULL CHECK (decision IN ('APPROVE', 'OBSERVE', 'IGNORE')),
    reason TEXT,
    decided_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    channel TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ops.paper_position (
    position_id TEXT PRIMARY KEY,
    signal_id TEXT NOT NULL REFERENCES ops.signal_alert(signal_id),
    entity_id TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('SELL_AVOID', 'BUY_CANDIDATE')),
    horizon TEXT NOT NULL CHECK (horizon IN ('SHORT', 'LONG')),
    approved_date DATE NOT NULL,
    entry_date DATE,
    entry_adj_close NUMERIC(14, 4),
    exit_date DATE,
    exit_adj_close NUMERIC(14, 4),
    holding_days INT NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (status IN ('PENDING_ENTRY', 'OPEN', 'CLOSED')),
    exit_reason TEXT,
    net_pnl_pct NUMERIC(8, 4),
    avoided_loss_pctp NUMERIC(8, 4)
);

CREATE TABLE IF NOT EXISTS ops.daily_portfolio_snapshot (
    trade_date DATE PRIMARY KEY,
    cum_return_pct NUMERIC(8, 4) NOT NULL,
    benchmark_cum_pct NUMERIC(8, 4) NOT NULL,
    alpha_pctp NUMERIC(8, 4) NOT NULL,
    mdd_pct NUMERIC(8, 4) NOT NULL,
    basket_avoided_loss_pctp NUMERIC(8, 4) NOT NULL,
    open_positions INT NOT NULL
);

INSERT INTO gold.dim_event_type (event_code, category, horizon, default_direction, description) VALUES
    ('REHAB_FILING', 'DISTRESSED', 'SHORT', 'SELL_AVOID', '회생절차 개시신청'),
    ('AUDIT_NON_CLEAN', 'DISTRESSED', 'SHORT', 'SELL_AVOID', '감사의견 비적정·거절·한정'),
    ('DILUTIVE_CB_BW', 'FINANCING', 'SHORT', 'SELL_AVOID', '전환사채(CB)·신주인수권부사채(BW) 발행'),
    ('PAID_IN_CAPITAL', 'FINANCING', 'SHORT', 'SELL_AVOID', '대규모 희석성 유상증자 결정'),
    ('MERGER_SPLIT', 'GOVERNANCE', 'SHORT', 'SELL_AVOID', '불리한 분할·합병·주식교환 결정'),
    ('MAJOR_CONTRACT', 'POSITIVE', 'SHORT', 'BUY_CANDIDATE', '대형 단일판매·공급계약 체결'),
    ('MAX_SHAREHOLDER_CHANGE', 'GOVERNANCE', 'LONG', 'SELL_AVOID', '잦은 최대주주 변경'),
    ('TREASURY_BURN', 'POSITIVE', 'LONG', 'BUY_CANDIDATE', '자기주식 소각 및 주주환원'),
    ('INSIDER_BUY', 'POSITIVE', 'LONG', 'BUY_CANDIDATE', '최대주주·모회사 연속 장내 지분 매입')
ON CONFLICT (event_code) DO NOTHING;
