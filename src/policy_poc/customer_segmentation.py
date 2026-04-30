"""客户特征工程与分层模块。

分层规则（PoC 简化版，基于阈值 + 链主加成）：

分层维度：
  policy_match_score — 政策匹配度（0-10），综合行业、园区、专精特新等因素
  financial_improvement_est — 财务改善预估，基于补贴+贴息对企业利润的提升比例
  is_core — 是否链主企业，链主在分层时可适度提升

分层结果（流入 strategy_engine 生成授信策略）：
  strong_positive（强利好）：政策匹配度高 + 财务改善预期显著
  neutral（中性）        ：政策有一定相关性但受益有限
  no_adjustment（暂不调整）：政策匹配度低或财务改善有限
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from policy_poc.schemas import PolicyScore


def build_customer_features(
    customers_df: pd.DataFrame,
    loans_df: pd.DataFrame,
    policy_score: PolicyScore,
    target_industries: list[str],
    rules: dict[str, Any],
) -> pd.DataFrame:
    """为每个存量客户构建特征向量。

    policy_match_score（0-10）计算逻辑：
      - 行业匹配（在 target_industries 中）：+4
      - 重点园区（德阳/高端装备/重装）：+3
      - 专精特新企业：+3
      - 上限截断为 10

    financial_improvement_est 计算公式：
      fi = (设备投资 × 3.5%补贴 + 贷款余额 × 2.2%贴息) / 上年利润
      反映补贴和贴息对企业利润的相对改善程度。
      若上年利润 ≤ 0 或无贷款数据，fi = 0。

    Args:
        customers_df: 客户主数据（需已包含 graph_model 标记的 is_core 字段）
        loans_df: 贷款明细，按 customer_id 关联
        policy_score: 已评分的政策对象
        target_industries: 政策目标行业列表
        rules: rules.yaml 完整字典

    Returns:
        DataFrame，列：customer_id, customer_name, policy_match_score,
        is_core, financial_improvement_est, segment（初始为空）
    """
    existing = customers_df[customers_df["is_existing_customer"]].copy()
    features: list[dict[str, Any]] = []

    for _, row in existing.iterrows():
        cid = row["customer_id"]

        # --- policy_match_score (0–10) ---
        match_score = 0.0

        # Industry match — use "industry" field (Chinese label) with fallback to "industry_code"
        cust_industry = str(row.get("industry", "") or row.get("industry_code", ""))
        if cust_industry in target_industries:
            match_score += 4

        # Park bonus — key industrial parks
        park = str(row.get("park_name", ""))
        if any(kw in park for kw in ["德阳", "高端装备", "重装"]):
            match_score += 3

        # Specialized enterprise bonus
        if row.get("is_specialized_enterprise", False):
            match_score += 3

        match_score = min(match_score, 10)

        # --- is_core ---
        is_core = bool(row.get("is_core", False))

        # --- financial_improvement_est ---
        loan_row = loans_df[loans_df["customer_id"] == cid]
        if not loan_row.empty and row["last_year_profit"] > 0:
            equipment_invest = float(row.get("equipment_investment", 0))
            loan_balance = float(loan_row.iloc[0]["loan_balance"])
            profit = float(row["last_year_profit"])
            fi = ((equipment_invest * 0.035) + (loan_balance * 0.022)) / profit
        else:
            fi = 0.0

        features.append(
            {
                "customer_id": cid,
                "customer_name": row["customer_name"],
                "policy_match_score": match_score,
                "is_core": is_core,
                "financial_improvement_est": round(fi, 4),
                "segment": "",
            }
        )

    return pd.DataFrame(features)


def segment_customers(
    features_df: pd.DataFrame, rules: dict[str, Any]
) -> pd.DataFrame:
    """按阈值规则对客户进行分层。

    分层规则（从上到下匹配，命中即止）：
    1. strong_positive: policy_match_score >= strong_threshold 且 fi > 0
    2. strong_positive（链主加成）: is_core=True 且 score >= neutral_threshold 且 fi > 0
       → 链主企业对产业链带动作用大，适度放宽分层门槛
    3. neutral: score >= neutral_threshold（不满足上述条件时）
    4. no_adjustment: 其余所有情况

    Args:
        features_df: build_customer_features 的输出
        rules: rules.yaml 完整字典（使用 customer_segmentation 段）

    Returns:
        同输入 DataFrame，`segment` 列已填充。
    """
    seg_rules = rules["customer_segmentation"]
    strong_threshold = seg_rules["strong_policy_score_threshold"]
    neutral_threshold = seg_rules["neutral_policy_score_threshold"]

    df = features_df.copy()
    segments: list[str] = []

    for _, row in df.iterrows():
        score = row["policy_match_score"]
        is_core = row["is_core"]
        fi = row["financial_improvement_est"]

        if score >= strong_threshold and fi > 0:
            segments.append("strong_positive")
        elif is_core and score >= neutral_threshold and fi > 0:
            # 链主加成：链主企业达到中性门槛即可升级为强利好
            segments.append("strong_positive")
        elif score >= neutral_threshold:
            segments.append("neutral")
        else:
            segments.append("no_adjustment")

    df["segment"] = segments
    return df
