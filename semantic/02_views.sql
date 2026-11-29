-- Semantic Layer: LLM 임의 통계 계산 방지 및 최소 표본(15건) 게이트 강제

CREATE OR REPLACE VIEW semantic.v_rule_car_stats AS
SELECT
    e.event_code,
    et.category,
    et.horizon,
    et.default_direction,
    c.relation_hop,
    COUNT(*)::INT AS sample_count,
    (COUNT(*) >= 15) AS is_statistically_valid,
    CASE WHEN COUNT(*) >= 15 THEN ROUND(AVG(c.car_5d_pct), 4) ELSE NULL END AS mean_car_5d_pct,
    CASE WHEN COUNT(*) >= 15 THEN ROUND(AVG(c.car_20d_pct), 4) ELSE NULL END AS mean_car_20d_pct,
    CASE WHEN COUNT(*) >= 15 THEN ROUND(AVG(c.car_60d_pct), 4) ELSE NULL END AS mean_car_60d_pct,
    CASE WHEN COUNT(*) >= 15 THEN ROUND(AVG(c.car_120d_pct), 4) ELSE NULL END AS mean_car_120d_pct,
    CASE WHEN COUNT(*) >= 15 THEN ROUND(AVG(c.avoided_loss_20d_pctp), 4) ELSE NULL END AS mean_avoided_loss_20d_pctp,
    CASE WHEN COUNT(*) >= 15 THEN ROUND(AVG(c.net_ret_after_cost_pct), 4) ELSE NULL END AS mean_net_ret_pct
FROM gold.fact_event_car c
JOIN gold.fact_disclosure_event e ON e.rcept_no = c.rcept_no
JOIN gold.dim_event_type et ON et.event_code = e.event_code
GROUP BY e.event_code, et.category, et.horizon, et.default_direction, c.relation_hop;

CREATE OR REPLACE VIEW semantic.v_rule_feedback_priority AS
SELECT
    a.rule_id,
    a.target_entity_id,
    et.category,
    COUNT(*)::INT AS total_alerts,
    COUNT(*) FILTER (WHERE d.decision = 'APPROVE')::INT AS approve_count,
    COUNT(*) FILTER (WHERE d.decision = 'IGNORE')::INT AS ignore_count,
    ROUND(
        COUNT(*) FILTER (WHERE d.decision = 'APPROVE')::NUMERIC / NULLIF(COUNT(d.signal_id), 0),
        4
    ) AS adoption_rate,
    -- 위험(DISTRESSED) 규칙은 무시 이력이 있어도 우선순위를 낮추지 않음
    CASE
        WHEN et.category = 'DISTRESSED' THEN 1.00
        WHEN COUNT(*) FILTER (WHERE d.decision = 'IGNORE') >= 3 THEN 0.50
        ELSE 1.00
    END AS priority_multiplier
FROM ops.signal_alert a
JOIN gold.fact_disclosure_event e ON e.rcept_no = a.source_rcept_no
JOIN gold.dim_event_type et ON et.event_code = e.event_code
LEFT JOIN ops.hitl_decision d ON d.signal_id = a.signal_id
GROUP BY a.rule_id, a.target_entity_id, et.category;

CREATE OR REPLACE VIEW semantic.v_paper_performance AS
SELECT
    COUNT(*) FILTER (WHERE direction = 'BUY_CANDIDATE' AND horizon = 'SHORT' AND status = 'CLOSED')::INT AS short_closed_count,
    ROUND(AVG(net_pnl_pct) FILTER (WHERE direction = 'BUY_CANDIDATE' AND horizon = 'SHORT' AND status = 'CLOSED'), 4) AS short_mean_net_pnl_pct,
    COUNT(*) FILTER (WHERE direction = 'SELL_AVOID' AND avoided_loss_pctp IS NOT NULL)::INT AS sell_defense_count,
    ROUND(AVG(avoided_loss_pctp) FILTER (WHERE direction = 'SELL_AVOID'), 4) AS mean_basket_avoided_loss_pctp,
    COUNT(*) FILTER (WHERE direction = 'BUY_CANDIDATE' AND horizon = 'LONG' AND status IN ('OPEN', 'CLOSED'))::INT AS long_tracked_count,
    ROUND(AVG(net_pnl_pct) FILTER (WHERE direction = 'BUY_CANDIDATE' AND horizon = 'LONG'), 4) AS long_mean_mtm_pct,
    (SELECT MIN(mdd_pct) FROM ops.daily_portfolio_snapshot) AS worst_mdd_pct
FROM ops.paper_position;
