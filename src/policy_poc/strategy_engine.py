"""授信策略生成模块 — 按客户分层生成差异化信贷策略。

策略逻辑（PoC 简化版）：
  strong_positive（强利好）→ 利率下调 + 额度上浮
    - 政策匹配度高，补贴+贴息直接降低企业融资成本
    - 链主企业额外降息 5BP，因其对产业链带动作用更大
  neutral（中性）→ 维持现状 + 进入观察名单
    - 政策有一定相关性但直接受益有限，不宜贸然调整
  no_adjustment（暂不调整）→ 加强贷后监控
    - 政策匹配度低或财务改善有限，需关注潜在风险

各字段含义：
  rate_cut_bp: 降息幅度，单位 BP（1BP = 0.01%）
  credit_limit_increase_pct: 额度上浮比例（0.15 = 15%）
  credit_limit_increase_amount: 额度上浮绝对值（万元）
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def generate_credit_strategies(
    features_df: pd.DataFrame,
    loans_df: pd.DataFrame,
    rules: dict[str, Any],
) -> pd.DataFrame:
    """Generate credit strategies for each customer based on their segment.

    Args:
        features_df: Customer features with segment labels.
        loans_df: Loan records keyed by customer_id.
        rules: Full rules dict (strategy_generation section).

    Returns:
        DataFrame with strategy columns: rate_cut_bp, credit_limit_increase_pct,
        credit_limit_increase_amount, action, reason, plus customer context.
    """
    strat_rules = rules["strategy_generation"]
    sp_rules = strat_rules["strong_positive"]
    # neutral 和 no_adjustment 策略当前为固定逻辑，配置中的 action 字段预留后续扩展
    _ = strat_rules["neutral"]        # 保留读取，后续可替换硬编码逻辑
    _ = strat_rules["no_adjustment"]

    strategies: list[dict[str, Any]] = []

    for _, row in features_df.iterrows():
        cid = row["customer_id"]
        segment = row["segment"]
        is_core = row["is_core"]
        fi = row["financial_improvement_est"]
        score = row["policy_match_score"]

        # Lookup loan data
        loan_row = loans_df[loans_df["customer_id"] == cid]
        if loan_row.empty:
            current_limit = 0.0
            loan_balance = 0.0
        else:
            current_limit = float(loan_row.iloc[0]["credit_limit"])
            loan_balance = float(loan_row.iloc[0]["loan_balance"])

        # --- Strategy per segment ---
        if segment == "strong_positive":
            rate_cut = sp_rules["rate_cut_bp_base"]
            if is_core:
                rate_cut += sp_rules["rate_cut_bp_core_bonus"]
            increase_pct = sp_rules["credit_limit_increase_pct"]
            increase_amount = current_limit * increase_pct
            action = "rate_cut_and_limit_increase"

            reason_parts = [f"政策匹配度较高(score={score})"]
            if is_core:
                reason_parts.append("该企业为产业链链主企业")
            if fi > 0:
                reason_parts.append(f"财务改善预估为{fi:.2%}")
            reason = "；".join(reason_parts)

        elif segment == "neutral":
            rate_cut = 0.0
            increase_pct = 0.0
            increase_amount = 0.0
            action = "maintain_and_watch"
            reason = "政策有一定相关性，但直接受益有限，建议观察"

        else:  # no_adjustment
            rate_cut = 0.0
            increase_pct = 0.0
            increase_amount = 0.0
            action = "post_loan_monitoring"
            reason = "政策匹配度较低或财务改善有限，建议加强贷后监控"

        strategies.append(
            {
                "customer_id": cid,
                "customer_name": row["customer_name"],
                "segment": segment,
                "policy_match_score": score,
                "is_core": is_core,
                "financial_improvement_est": fi,
                "loan_balance": loan_balance,
                "current_credit_limit": current_limit,
                "rate_cut_bp": rate_cut,
                "credit_limit_increase_pct": increase_pct,
                "credit_limit_increase_amount": round(increase_amount, 1),
                "action": action,
                "reason": reason,
            }
        )

    return pd.DataFrame(strategies)
