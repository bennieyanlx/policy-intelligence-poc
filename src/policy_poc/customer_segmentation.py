"""Customer segmentation — feature engineering and rule-based classification.

Segments:
  - strong_positive : 强利好
  - neutral         : 中性
  - no_adjustment   : 暂不调整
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
    """Engineer features for each existing customer.

    Args:
        customers_df: Customer master (must include is_core after graph enrichment).
        loans_df: Loan records keyed by customer_id.
        policy_score: Scored policy.
        target_industries: Industries targeted by the policy.
        rules: Full rules dict (customer_segmentation section).

    Returns:
        DataFrame with columns: customer_id, customer_name, policy_match_score,
        is_core, financial_improvement_est, segment (initially empty).
    """
    existing = customers_df[customers_df["is_existing_customer"]].copy()
    features: list[dict[str, Any]] = []

    for _, row in existing.iterrows():
        cid = row["customer_id"]

        # --- policy_match_score (0–10) ---
        match_score = 0.0

        # Industry match
        if row["industry_code"] in target_industries:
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
    """Classify customers into segments based on thresholds.

    Args:
        features_df: Output of build_customer_features.
        rules: Full rules dict (customer_segmentation section).

    Returns:
        Same DataFrame with `segment` column populated.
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
            # Core bonus: chain leaders at neutral+ threshold get upgraded
            segments.append("strong_positive")
        elif score >= neutral_threshold:
            segments.append("neutral")
        else:
            segments.append("no_adjustment")

    df["segment"] = segments
    return df
