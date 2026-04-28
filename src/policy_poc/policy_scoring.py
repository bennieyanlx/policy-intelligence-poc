"""Policy scoring — rule-based parsing and intensity scoring.

No NLP models. Uses keyword matching and regex for percentage extraction.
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

    # 1. Tone score — keyword counting
    tone_score = _compute_tone_score(text, scoring_rules)

    # 2. Tool score — parse percentages for subsidy / interest discount
    tool_score, matched_tools = _compute_tool_score(text, scoring_rules)

    # 3. Breadth score — number of matched industries
    breadth_score = len(policy.target_industries) * scoring_rules["breadth"]["industry_weight"]

    # 4. Raw and normalized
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
    """Extract tool scores from percentage mentions in text.

    Looks for patterns like '补贴3.5%', '贴息2.2%', '税收减免'.
    """
    weights = rules["tool_weights"]
    score = 0.0
    matched: list[str] = []

    # Subsidy: match "补贴X.X%" or "补贴X%"
    subsidy_match = re.search(r"补贴\s*(\d+(?:\.\d+)?)\s*%", text)
    if subsidy_match:
        pct = float(subsidy_match.group(1))
        score += pct * weights["subsidy"]
        matched.append(f"subsidy_{pct}%")

    # Interest discount: match "贴息X.X%" or "贴息X%"
    discount_match = re.search(r"贴息\s*(\d+(?:\.\d+)?)\s*%", text)
    if discount_match:
        pct = float(discount_match.group(1))
        score += pct * weights["interest_discount"]
        matched.append(f"interest_discount_{pct}%")

    # Tax reduction: keyword-based, fixed contribution
    if re.search(r"税收减免|加计扣除|税收优惠", text):
        score += weights["tax_reduction"]
        matched.append("tax_reduction")

    return score, matched
