"""政策评分模块 — 基于规则引擎的政策文本解析与力度评分。

评分由三部分组成：
  1. tone_score（基调分）：统计"支持/鼓励/培育/推动/促进"等关键词出现次数
  2. tool_score（工具分）：正则提取补贴百分比和贴息百分比，乘以权重
  3. breadth_score（广度分）：目标行业数量 × 行业权重

raw_score = tone_score + tool_score + breadth_score
normalized_score = raw_score / max_raw_score × 10（截断至 [0, 10]）

PoC 简化：纯规则引擎，不调用 NLP 模型或外部服务。
后续可替换为 NLP 打标 + 实体识别方案。
"""

from __future__ import annotations

import re
from typing import Any

from policy_poc.schemas import PolicyDocument, PolicyScore


def score_policy(policy: PolicyDocument, rules: dict[str, Any]) -> PolicyScore:
    """Score a policy document on tone, tools, and breadth dimensions.

    Args:
        policy: The policy document to score.
        rules: The policy_scoring section from rules.yaml.

    Returns:
        PolicyScore with normalized_score in [0, 10].
    """
    scoring_rules = rules["policy_scoring"]
    text = policy.text

    # 1. 基调分：统计"支持/鼓励/培育/推动/促进"等关键词出现频次
    tone_score = _compute_tone_score(text, scoring_rules)

    # 2. 工具分：正则提取"补贴3.5%"、"贴息2.2%"百分比，乘以权重；识别"税收减免"关键词
    tool_score, matched_tools = _compute_tool_score(text, scoring_rules)

    # 3. 广度分：受影响的行业数量 × 每个行业权重
    breadth_score = len(policy.target_industries) * scoring_rules["breadth"]["industry_weight"]

    # 4. 综合：raw = 基调 + 工具 + 广度；归一化 = raw/max_raw*10，截断至 [0,10]
    raw_score = tone_score + tool_score + breadth_score
    max_raw = scoring_rules["max_raw_score"]
    normalized_score = min(raw_score / max_raw * 10, 10)
    normalized_score = max(normalized_score, 0)

    return PolicyScore(
        policy_id=policy.policy_id,
        tone_score=tone_score,
        tool_score=tool_score,
        breadth_score=breadth_score,
        raw_score=raw_score,
        normalized_score=round(normalized_score, 2),
        matched_tools=matched_tools,
        matched_industries=policy.target_industries,
    )


def _compute_tone_score(text: str, rules: dict[str, Any]) -> float:
    """Count support keywords and map to a tone score."""
    keywords = rules["tone_keywords"]["support"]
    threshold = rules["tone_score"]["strong_support_threshold"]
    max_score = rules["tone_score"]["strong_support_score"]

    count = sum(text.count(kw) for kw in keywords)

    if count >= threshold:
        return float(max_score)
    return min(float(count), float(max_score))


def _compute_tool_score(text: str, rules: dict[str, Any]) -> tuple[float, list[str]]:
    """从政策文本中提取政策工具力度分。

    工具分 = 补贴百分比 × subsidy_weight
           + 贴息百分比 × interest_discount_weight
           + tax_reduction_weight（出现税收减免关键词即给固定分）

    例如：文本含"补贴3.5%"和"贴息2.2%" →
          tool_score = 3.5*10 + 2.2*5 + 3（税收减免）= 35 + 11 + 3 = 49
    """
    weights = rules["tool_weights"]
    score = 0.0
    matched: list[str] = []

    # 补贴：正则匹配 "补贴3.5%" 或 "补贴3%"
    subsidy_match = re.search(r"补贴\s*(\d+(?:\.\d+)?)\s*%", text)
    if subsidy_match:
        pct = float(subsidy_match.group(1))
        score += pct * weights["subsidy"]
        matched.append(f"subsidy_{pct}%")

    # 贴息：正则匹配 "贴息2.2%" 或 "贴息2%"
    discount_match = re.search(r"贴息\s*(\d+(?:\.\d+)?)\s*%", text)
    if discount_match:
        pct = float(discount_match.group(1))
        score += pct * weights["interest_discount"]
        matched.append(f"interest_discount_{pct}%")

    # 税收减免：关键词匹配，命中即给固定权重分
    if re.search(r"税收减免|加计扣除|税收优惠", text):
        score += weights["tax_reduction"]
        matched.append("tax_reduction")

    return score, matched
