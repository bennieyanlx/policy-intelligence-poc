"""政策评分模块 — 证据抽取式政策文本量化引擎。

核心思路：
  1. 先把政策文本拆成句子/条款，做“证据抽取”；
  2. 再分别计算政策基调、政策工具、影响广度三个 0-10 维度分；
  3. 最后按权重合成为 0-10 的 normalized_score；
  4. 输出每个得分背后的 evidence，便于排查误匹配和调参。

相比旧版“关键词计数 + 百分比直接乘权重”，新版避免了以下问题：
  - “不再支持/严禁支持”等负向表述被误判为正向；
  - “补贴20%”导致 raw_score 爆表；
  - 只识别“补贴3.5%/贴息2.2%”这类固定模板，漏掉“奖补/奖励/资助/风险补偿”等常见政策工具；
  - 只返回分数，不返回命中原文，后续难以人工校验。

配置主要放在 configs/rules.yaml 的 policy_scoring 节点；本模块保留了旧版配置的 fallback，
即便 rules.yaml 还没升级，也能运行。
"""

from __future__ import annotations

import re
from typing import Any

from policy_poc.schemas import PolicyDocument, PolicyScore


# ---------------------------------------------------------------------------
# Defaults used when rules.yaml does not yet contain the new config blocks.
# ---------------------------------------------------------------------------

DEFAULT_POLICY_SCORING_RULES: dict[str, Any] = {
    "dimension_weights": {
        "tone": 0.25,
        "tool": 0.55,
        "breadth": 0.20,
    },
    "tone": {
        "max_score": 10,
        "per_clause_cap": 3,
        "categories": {
            "strong_positive": {
                "score": 2.0,
                "keywords": [
                    "重点支持",
                    "优先支持",
                    "大力支持",
                    "加大支持",
                    "加快推进",
                    "加快构建",
                    "重点培育",
                    "强化保障",
                    "加大力度",
                ],
            },
            "positive": {
                "score": 1.0,
                "keywords": ["支持", "鼓励", "促进", "推动", "培育", "提升", "壮大", "完善", "落实"],
            },
            "weak_positive": {
                "score": 0.5,
                "keywords": ["引导", "探索", "有条件", "适时", "稳妥推进", "试点"],
            },
            "negative": {
                "score": -2.5,
                "keywords": [
                    "不得",
                    "严禁",
                    "禁止",
                    "限制",
                    "不再支持",
                    "不予支持",
                    "不予补贴",
                    "不享受",
                    "退出",
                    "压减",
                    "取消",
                ],
            },
        },
    },
    "tools": {
        "max_score": 10,
        "diversity_bonus": {
            "2": 0.5,
            "3": 1.2,
            "5": 2.0,
        },
        "specificity_bonus": {
            "has_rate_or_amount": 0.5,
            "has_clear_beneficiary": 0.5,
        },
        "tool_rules": {
            "subsidy": {
                "label": "财政补贴/奖补",
                "keywords": ["补贴", "补助", "奖补", "奖励", "资助", "后补助", "财政支持"],
                "base_score": 1.8,
                "max_score": 4.5,
                "rate_score_factor": 0.40,
                "rate_score_cap": 2.8,
                "amount_score_bins": [
                    {"min_wan": 1000, "score": 2.5},
                    {"min_wan": 500, "score": 2.0},
                    {"min_wan": 100, "score": 1.2},
                    {"min_wan": 1, "score": 0.6},
                ],
            },
            "interest_discount": {
                "label": "贷款贴息",
                "keywords": ["贴息", "贷款贴息", "融资贴息", "利息补贴"],
                "base_score": 1.5,
                "max_score": 3.8,
                "rate_score_factor": 0.50,
                "rate_score_cap": 2.2,
                "amount_score_bins": [
                    {"min_wan": 500, "score": 1.8},
                    {"min_wan": 100, "score": 1.0},
                    {"min_wan": 1, "score": 0.5},
                ],
            },
            "tax_reduction": {
                "label": "税收优惠",
                "keywords": ["税收减免", "税收优惠", "加计扣除", "增值税即征即退", "所得税优惠", "减按", "免征"],
                "base_score": 2.2,
                "max_score": 3.5,
                "rate_score_factor": 0.15,
                "rate_score_cap": 1.0,
            },
            "guarantee": {
                "label": "融资担保/风险补偿",
                "keywords": ["融资担保", "担保费补贴", "风险补偿", "贷款风险补偿", "增信", "担保支持"],
                "base_score": 1.8,
                "max_score": 3.5,
                "rate_score_factor": 0.20,
                "rate_score_cap": 1.5,
            },
            "credit": {
                "label": "信贷支持",
                "keywords": ["信贷支持", "贷款支持", "授信", "专项贷款", "优惠利率贷款", "绿色信贷"],
                "base_score": 1.4,
                "max_score": 3.0,
                "rate_score_factor": 0.20,
                "rate_score_cap": 1.2,
            },
            "procurement": {
                "label": "政府采购/首购首用",
                "keywords": ["政府采购", "首购首用", "应用示范", "示范应用", "推广应用"],
                "base_score": 1.6,
                "max_score": 3.0,
                "rate_score_factor": 0.10,
                "rate_score_cap": 0.8,
            },
            "fund": {
                "label": "产业基金/专项资金",
                "keywords": ["产业基金", "引导基金", "专项资金", "专项基金", "基金支持"],
                "base_score": 1.8,
                "max_score": 3.8,
                "rate_score_factor": 0.10,
                "rate_score_cap": 0.8,
            },
        },
    },
    "breadth": {
        "max_score": 10,
        "industry_weight": 2.5,
        "chain_bonus": 1.0,
        "regional_bonus": 1.0,
        "industry_keywords": {
            "制造业": ["制造业", "制造", "装备制造"],
            "新型工业化": ["新型工业化", "工业化"],
            "智改数转": ["智改数转", "智能制造", "数字化转型"],
            "5G": ["5G", "通信网络", "信息传输"],
            "人工智能": ["人工智能", "大模型", "智能"],
            "数字经济": ["数字经济", "数据产业", "数据要素"],
            "新材料": ["新材料", "化学原料", "化学纤维"],
            "稀土": ["稀土"],
            "化工": ["化工", "化学"],
            "能源化工": ["能源化工", "能源"],
            "动力电池产业": ["动力电池", "电池回收"],
            "新能源汽车": ["新能源汽车", "智能网联汽车"],
            "装备制造": ["装备制造", "高端装备", "能源装备"],
        },
    },
}


NEGATIVE_CONTEXT_WORDS = [
    "不得",
    "严禁",
    "禁止",
    "限制",
    "不再支持",
    "不予支持",
    "不予补贴",
    "不享受",
    "取消",
    "退出",
    "压减",
]

CLEAR_BENEFICIARY_WORDS = ["企业", "项目", "园区", "链主", "配套企业", "专精特新", "产业链", "中小企业"]
CLEAR_ACTION_WORDS = ["给予", "享受", "落实", "安排", "设立", "兑现", "发放", "支持"]
CHAIN_WORDS = ["产业链", "供应链", "上下游", "链主", "配套企业", "建圈强链"]
REGIONAL_WORDS = ["全省", "省内", "四川省内", "本省", "区域", "各市", "各地"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def score_policy(policy: PolicyDocument, rules: dict[str, Any]) -> PolicyScore:
    """Score a policy document using evidence-first parsing.

    Args:
        policy: The policy document to score.
        rules: Full rules.yaml dict or the policy_scoring sub-dict.

    Returns:
        PolicyScore with:
          - tone_score / tool_score / breadth_score: each in [0, 10]
          - raw_score: weighted composite score in [0, 10]
          - normalized_score: same scale as raw_score, rounded to 2 decimals
          - matched_*_details: evidence spans for debugging and rule tuning
    """
    scoring_rules = _resolve_policy_scoring_rules(rules)

    text = _normalize_text(policy.text)
    clauses = _split_clauses(text)

    tone_score, tone_details = _compute_tone_score(clauses, scoring_rules)
    tool_score, tool_details = _compute_tool_score(clauses, scoring_rules)
    policy_industries_for_scoring = _policy_industries_for_scoring(policy)
    breadth_score, matched_industries, industry_details = _compute_breadth_score(
        text=text,
        policy_target_industries=policy_industries_for_scoring,
        rules=scoring_rules,
    )

    weights = _normalize_weights(scoring_rules.get("dimension_weights", {}))
    raw_score = (
        tone_score * weights["tone"]
        + tool_score * weights["tool"]
        + breadth_score * weights["breadth"]
    )
    normalized_score = _clamp(raw_score, 0.0, 10.0)

    matched_tools = [
        _format_tool_summary(item)
        for item in tool_details
        if item.get("type") != "__aggregate__" and item.get("score", 0) > 0
    ]

    return PolicyScore(
        policy_id=policy.policy_id,
        tone_score=round(tone_score, 2),
        tool_score=round(tool_score, 2),
        breadth_score=round(breadth_score, 2),
        raw_score=round(raw_score, 2),
        normalized_score=round(normalized_score, 2),
        matched_tools=matched_tools,
        matched_industries=matched_industries,
        matched_tone_signals=tone_details,
        matched_tool_details=tool_details,
        matched_industry_details=industry_details,
        evidence_summary={
            "scoring_version": "evidence_v2",
            "dimension_weights": weights,
            "weighted_contributions": {
                "tone": round(tone_score * weights["tone"], 2),
                "tool": round(tool_score * weights["tool"], 2),
                "breadth": round(breadth_score * weights["breadth"], 2),
            },
            "clause_count": len(clauses),
        },
    )


# ---------------------------------------------------------------------------
# Rule resolving / compatibility
# ---------------------------------------------------------------------------


def _resolve_policy_scoring_rules(rules: dict[str, Any]) -> dict[str, Any]:
    """Return merged policy_scoring rules with defaults.

    Accepts either:
      - the full rules.yaml dict: {"policy_scoring": {...}}
      - the policy_scoring sub-dict itself

    New keys override defaults. Old keys are mapped into the new structure where possible.
    """
    user_rules = rules.get("policy_scoring", rules)
    merged = _deep_merge(DEFAULT_POLICY_SCORING_RULES, user_rules)

    # Backward compatibility: old `tone_keywords` + `tone_score` config.
    if "tone_keywords" in user_rules:
        support_keywords = user_rules.get("tone_keywords", {}).get("support", [])
        if support_keywords:
            merged["tone"]["categories"]["positive"]["keywords"] = support_keywords

    if "tone_score" in user_rules:
        old_tone = user_rules.get("tone_score", {})
        if "strong_support_score" in old_tone:
            merged["tone"]["max_score"] = old_tone["strong_support_score"]

    # Backward compatibility: old `tool_weights` config.
    # They used pct * weight, which can explode; here weights are gently converted to factors.
    if "tool_weights" in user_rules:
        old_weights = user_rules.get("tool_weights", {})
        tool_rules = merged["tools"]["tool_rules"]
        if "subsidy" in old_weights and "subsidy" in tool_rules:
            tool_rules["subsidy"]["rate_score_factor"] = min(float(old_weights["subsidy"]) / 25.0, 0.8)
        if "interest_discount" in old_weights and "interest_discount" in tool_rules:
            tool_rules["interest_discount"]["rate_score_factor"] = min(
                float(old_weights["interest_discount"]) / 10.0, 0.8
            )
        if "tax_reduction" in old_weights and "tax_reduction" in tool_rules:
            tool_rules["tax_reduction"]["base_score"] = min(float(old_weights["tax_reduction"]), 3.5)

    return merged


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into a copy of base."""
    result: dict[str, Any] = {}
    for key, value in base.items():
        if isinstance(value, dict):
            result[key] = _deep_merge(value, {})
        elif isinstance(value, list):
            result[key] = [item.copy() if isinstance(item, dict) else item for item in value]
        else:
            result[key] = value

    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _normalize_weights(weights: dict[str, Any]) -> dict[str, float]:
    """Normalize dimension weights so tone + tool + breadth = 1."""
    default = DEFAULT_POLICY_SCORING_RULES["dimension_weights"]
    resolved = {
        "tone": float(weights.get("tone", default["tone"])),
        "tool": float(weights.get("tool", default["tool"])),
        "breadth": float(weights.get("breadth", default["breadth"])),
    }
    total = sum(resolved.values())
    if total <= 0:
        return dict(default)
    return {key: value / total for key, value in resolved.items()}


def _policy_industries_for_scoring(policy: PolicyDocument) -> list[str]:
    """Return curated policy-direction industries when available.

    The spreadsheet's ``政策方向`` field has already been manually/semantically
    screened, so it should override the old text-only industry extraction. For
    legacy/sample policies, fall back to ``target_industries``.
    """
    curated_industries = getattr(policy, "industry", None) or []
    if curated_industries:
        return [item for item in curated_industries if item and item not in {"其他", "其它"}]
    return policy.target_industries


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    """Normalize whitespace and common full-width symbols while preserving Chinese text."""
    replacements = {
        "％": "%",
        "，": "，",
        "；": "；",
        "（": "(",
        "）": ")",
        "：": "：",
        "\u3000": " ",
    }
    normalized = text or ""
    for src, dst in replacements.items():
        normalized = normalized.replace(src, dst)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{2,}", "\n", normalized)
    return normalized.strip()


def _split_clauses(text: str) -> list[str]:
    """Split policy text into sentence/clause-like units.

    Chinese policies frequently put a whole measure into one numbered item. Splitting on major punctuation
    gives us short enough evidence windows without requiring a full NLP tokenizer.
    """
    parts = re.split(r"[。；;！？!?\n]+", text)
    clauses = []
    for part in parts:
        clause = part.strip(" \t，,：:")
        if len(clause) >= 2:
            clauses.append(clause)
    return clauses


def _evidence_context(text: str, start: int, end: int, window: int = 36) -> str:
    """Return a compact context window around a match."""
    left = max(0, start - window)
    right = min(len(text), end + window)
    return text[left:right].strip(" ，,；;。")


# ---------------------------------------------------------------------------
# Tone scoring
# ---------------------------------------------------------------------------


def _compute_tone_score(clauses: list[str], rules: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    """Compute policy tone score from positive/negative action words.

    The unit of scoring is a clause, not the whole document keyword count. This reduces the risk that a repeated
    word in one paragraph dominates the score.
    """
    tone_rules = rules.get("tone", {})
    categories = tone_rules.get("categories", {})
    max_score = float(tone_rules.get("max_score", 10))
    per_clause_cap = float(tone_rules.get("per_clause_cap", 3))

    total = 0.0
    details: list[dict[str, Any]] = []

    for clause in clauses:
        clause_matches: list[dict[str, Any]] = []
        clause_score = 0.0

        # Negative is evaluated first; it can cancel positive words in the same clause.
        for category_name in ["negative", "strong_positive", "positive", "weak_positive"]:
            category = categories.get(category_name, {})
            keywords = category.get("keywords", [])
            category_score = float(category.get("score", 0))

            for keyword in _unique_keywords_found(clause, keywords):
                # Avoid double-counting generic "支持" inside "重点支持" if both occur at same evidence window.
                if _is_redundant_generic_tone(keyword, category_name, clause_matches):
                    continue
                clause_matches.append(
                    {
                        "category": category_name,
                        "keyword": keyword,
                        "score": category_score,
                        "evidence": clause,
                    }
                )
                clause_score += category_score

        if not clause_matches:
            continue

        # Cap positive contribution per clause, but keep full negative penalty.
        if clause_score > 0:
            clause_score = min(clause_score, per_clause_cap)
        total += clause_score

        details.extend(clause_matches)

    score = _clamp(total, 0.0, max_score)
    return score, details


def _unique_keywords_found(text: str, keywords: list[str]) -> list[str]:
    """Return matched keywords once, ordered by length descending to prioritize specific phrases."""
    found = [kw for kw in keywords if kw and kw in text]
    return sorted(set(found), key=lambda item: (-len(item), item))


def _is_redundant_generic_tone(
    keyword: str,
    category_name: str,
    existing_matches: list[dict[str, Any]],
) -> bool:
    """Prevent generic positive words from being counted again inside stronger phrases."""
    if category_name not in {"positive", "weak_positive"}:
        return False
    return any(keyword in str(item.get("keyword", "")) and keyword != item.get("keyword") for item in existing_matches)


# ---------------------------------------------------------------------------
# Tool extraction and scoring
# ---------------------------------------------------------------------------


def _compute_tool_score(clauses: list[str], rules: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    """Extract policy tools and compute a capped 0-10 tool score."""
    tool_section = rules.get("tools", {})
    tool_rules = tool_section.get("tool_rules", {})
    max_total_score = float(tool_section.get("max_score", 10))

    details: list[dict[str, Any]] = []
    score_by_type: dict[str, float] = {}

    for tool_type, tool_rule in tool_rules.items():
        label = tool_rule.get("label", tool_type)
        keywords = tool_rule.get("keywords", [])
        if not keywords:
            continue

        type_score = 0.0
        type_details: list[dict[str, Any]] = []

        for clause in clauses:
            matched_keywords = _unique_keywords_found(clause, keywords)
            if not matched_keywords:
                continue

            if _is_negative_context(clause):
                type_details.append(
                    {
                        "type": tool_type,
                        "label": label,
                        "keywords": matched_keywords,
                        "score": 0.0,
                        "rates_pct": [],
                        "amounts_wan": [],
                        "certainty": "negative_or_excluded",
                        "evidence": clause,
                    }
                )
                continue

            rates = _extract_percentages(clause)
            amounts = _extract_money_amounts_wan(clause)
            evidence_score = _score_one_tool_evidence(
                tool_rule=tool_rule,
                rates_pct=rates,
                amounts_wan=amounts,
                clause=clause,
            )
            type_score += evidence_score
            type_details.append(
                {
                    "type": tool_type,
                    "label": label,
                    "keywords": matched_keywords,
                    "score": round(evidence_score, 2),
                    "rates_pct": rates,
                    "amounts_wan": amounts,
                    "certainty": _infer_certainty(clause, rates, amounts),
                    "evidence": clause,
                }
            )

        type_max_score = float(tool_rule.get("max_score", 3))
        capped_type_score = min(type_score, type_max_score)
        if type_details:
            score_by_type[tool_type] = capped_type_score
            # Store only positive evidence by default; keep negative evidence only if there is no positive hit.
            positives = [item for item in type_details if item.get("score", 0) > 0]
            details.extend(positives if positives else type_details[:1])

    base_score = sum(score_by_type.values())
    diversity_bonus = _compute_diversity_bonus(score_by_type, tool_section.get("diversity_bonus", {}))
    specificity_bonus = _compute_specificity_bonus(details, tool_section.get("specificity_bonus", {}))
    total_score = _clamp(base_score + diversity_bonus + specificity_bonus, 0.0, max_total_score)

    if details:
        details.append(
            {
                "type": "__aggregate__",
                "label": "工具聚合加分",
                "keywords": [],
                "score": round(diversity_bonus + specificity_bonus, 2),
                "rates_pct": [],
                "amounts_wan": [],
                "certainty": "derived",
                "evidence": f"工具类型数={len(score_by_type)}，多样性加分={diversity_bonus:.2f}，明确性加分={specificity_bonus:.2f}",
            }
        )

    return total_score, details


def _score_one_tool_evidence(
    tool_rule: dict[str, Any],
    rates_pct: list[float],
    amounts_wan: list[float],
    clause: str,
) -> float:
    """Score one matched tool evidence clause before type-level capping.

    Keyword-only headings such as "加大补贴力度" are useful evidence, but they should
    not receive the same base score as concrete clauses like "给予最高补贴3.5%".
    """
    has_clear_action = any(word in clause for word in CLEAR_ACTION_WORDS)
    has_concrete_value = bool(rates_pct or amounts_wan)

    if not has_clear_action and not has_concrete_value:
        return float(tool_rule.get("keyword_only_score", 0.4))

    score = float(tool_rule.get("base_score", 1.0))

    if rates_pct:
        max_rate = max(rates_pct)
        rate_score_factor = float(tool_rule.get("rate_score_factor", 0.2))
        rate_score_cap = float(tool_rule.get("rate_score_cap", 2.0))
        score += min(max_rate * rate_score_factor, rate_score_cap)

    if amounts_wan:
        max_amount = max(amounts_wan)
        score += _score_amount(max_amount, tool_rule.get("amount_score_bins", []))

    # A clear action verb such as "给予/享受/落实" improves certainty slightly.
    if has_clear_action:
        score += 0.3

    return max(score, 0.0)


def _score_amount(amount_wan: float, bins: list[dict[str, Any]]) -> float:
    """Map amount cap/intensity to score using descending thresholds."""
    if not bins:
        return 0.0
    sorted_bins = sorted(bins, key=lambda item: float(item.get("min_wan", 0)), reverse=True)
    for item in sorted_bins:
        if amount_wan >= float(item.get("min_wan", 0)):
            return float(item.get("score", 0))
    return 0.0


def _compute_diversity_bonus(score_by_type: dict[str, float], bonus_rules: dict[str, Any]) -> float:
    """Add bonus when multiple policy tool types are present."""
    positive_type_count = sum(1 for score in score_by_type.values() if score > 0)
    bonus = 0.0
    for threshold_text, value in bonus_rules.items():
        try:
            threshold = int(threshold_text)
        except (TypeError, ValueError):
            continue
        if positive_type_count >= threshold:
            bonus = max(bonus, float(value))
    return bonus


def _compute_specificity_bonus(details: list[dict[str, Any]], bonus_rules: dict[str, Any]) -> float:
    """Reward evidence with concrete rate/amount and clear beneficiary."""
    bonus = 0.0
    positive_details = [item for item in details if item.get("score", 0) > 0 and item.get("type") != "__aggregate__"]
    if not positive_details:
        return 0.0

    if any(item.get("rates_pct") or item.get("amounts_wan") for item in positive_details):
        bonus += float(bonus_rules.get("has_rate_or_amount", 0.0))

    if any(any(word in item.get("evidence", "") for word in CLEAR_BENEFICIARY_WORDS) for item in positive_details):
        bonus += float(bonus_rules.get("has_clear_beneficiary", 0.0))

    return bonus


def _is_negative_context(clause: str) -> bool:
    """Return True if the clause contains exclusion/prohibition wording."""
    return any(word in clause for word in NEGATIVE_CONTEXT_WORDS)


def _infer_certainty(clause: str, rates_pct: list[float], amounts_wan: list[float]) -> str:
    """Classify evidence certainty for downstream inspection."""
    if _is_negative_context(clause):
        return "negative_or_excluded"
    if (rates_pct or amounts_wan) and any(word in clause for word in CLEAR_ACTION_WORDS):
        return "high"
    if rates_pct or amounts_wan:
        return "medium"
    return "keyword_only"


def _extract_percentages(text: str) -> list[float]:
    """Extract percentage values such as 3.5%, 50％, LPR的50%.

    The filter intentionally skips common eligibility thresholds, e.g.
    "研发投入占营业收入比例超过3%的企业". That 3% describes an entry condition,
    not the intensity of a subsidy/tax tool.
    """
    values: list[float] = []
    for match in re.finditer(r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?)\s*%", text):
        before = text[max(0, match.start() - 16): match.start()]
        after = text[match.end(): min(len(text), match.end() + 10)]
        context = before + match.group(0) + after
        if _looks_like_eligibility_threshold(context, before):
            continue

        value = float(match.group("value"))
        # Filter obviously irrelevant huge percentages; most policy rates are <= 100%.
        if 0 < value <= 100:
            values.append(value)
    return _dedupe_floats(values)


def _looks_like_eligibility_threshold(context: str, before: str) -> bool:
    """Heuristic: exclude percentages used as eligibility/ratio thresholds."""
    threshold_markers = [
        "比例超过",
        "比例不低于",
        "比例高于",
        "占营业收入",
        "占主营业务收入",
        "研发投入占",
        "收入比例",
        "资产负债率",
    ]
    if any(marker in context for marker in threshold_markers):
        return True
    # Example: "占比30%以上" is usually a condition rather than a tool rate.
    return "占比" in before or before.endswith("占")


def _extract_money_amounts_wan(text: str) -> list[float]:
    """Extract money amounts and convert to 万元.

    Supports examples:
      - 最高不超过500万元 -> 500
      - 给予100万元奖励 -> 100
      - 1亿元专项资金 -> 10000
      - 30万 -> 30
    """
    values: list[float] = []
    pattern = re.compile(r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>亿元|万元|亿|万)")
    for match in pattern.finditer(text):
        value = float(match.group("value"))
        unit = match.group("unit")
        if unit in {"亿元", "亿"}:
            value *= 10000
        # For 万/万元, value is already in 万元.
        if value > 0:
            values.append(value)
    return _dedupe_floats(values)


def _dedupe_floats(values: list[float]) -> list[float]:
    """Deduplicate floats while preserving order."""
    seen: set[float] = set()
    deduped: list[float] = []
    for value in values:
        rounded = round(value, 4)
        if rounded not in seen:
            seen.add(rounded)
            deduped.append(rounded)
    return deduped


def _format_tool_summary(item: dict[str, Any]) -> str:
    """Compact string kept for backward compatibility with existing reports/tests."""
    tool_type = item.get("type", "")
    if tool_type == "__aggregate__":
        return f"aggregate_bonus_{item.get('score', 0)}"

    label = item.get("label") or tool_type
    parts = [str(label)]
    rates = item.get("rates_pct") or []
    amounts = item.get("amounts_wan") or []
    if rates:
        parts.append("/".join(f"{rate:g}%" for rate in rates))
    if amounts:
        parts.append("/".join(f"{amount:g}万元" for amount in amounts))
    parts.append(f"score={item.get('score', 0)}")
    return ":".join(parts)


# ---------------------------------------------------------------------------
# Breadth / industry scoring
# ---------------------------------------------------------------------------


def _compute_breadth_score(
    text: str,
    policy_target_industries: list[str],
    rules: dict[str, Any],
) -> tuple[float, list[str], list[dict[str, Any]]]:
    """Compute policy influence breadth from Chinese industry labels and scope words."""
    breadth_rules = rules.get("breadth", {})
    max_score = float(breadth_rules.get("max_score", 10))
    industry_weight = float(breadth_rules.get("industry_weight", 2.5))

    details: list[dict[str, Any]] = []
    matched_terms: set[str] = set()

    # Match explicit Chinese industry labels from policy metadata
    for item in policy_target_industries:
        if not isinstance(item, str):
            continue
        industry_item = item.strip()
        if not industry_item or industry_item in {"其他", "其它"}:
            continue

        # C-code detection for legacy compatibility — still matches explicit codes in text
        if _is_industry_code(industry_item):
            matched_terms.add(industry_item)
            details.append({
                "industry_code": industry_item,
                "industry": industry_item,
                "match_type": "policy_metadata_code",
                "keyword": industry_item,
                "evidence": "PolicyDocument.target_industries",
            })
        else:
            # Chinese industry label
            matched_terms.add(industry_item)
            details.append({
                "industry_code": "",
                "industry": industry_item,
                "match_type": "policy_direction_metadata",
                "keyword": industry_item,
                "evidence": "PolicyDocument.industry from screening workbook",
            })

    # Match industry keywords from config (Chinese labels now)
    industry_keywords = breadth_rules.get("industry_keywords", {})
    for industry_label, keywords in industry_keywords.items():
        # Skip legacy C-code entries
        if _is_industry_code(industry_label):
            continue
        for keyword in keywords:
            if keyword and keyword in text:
                matched_terms.add(industry_label)
                details.append({
                    "industry_code": "",
                    "industry": industry_label,
                    "match_type": "keyword_mapping",
                    "keyword": keyword,
                    "evidence": _context_for_keyword(text, keyword),
                })
                # One keyword evidence per industry is enough for scoring/debugging.
                break

    score = len(matched_terms) * industry_weight

    if any(word in text for word in CHAIN_WORDS):
        chain_bonus = float(breadth_rules.get("chain_bonus", 0))
        score += chain_bonus
        details.append({
            "industry_code": "__scope__",
            "industry": "__scope__",
            "match_type": "chain_scope_bonus",
            "keyword": "产业链/上下游/链主",
            "score_bonus": chain_bonus,
            "evidence": _first_context_for_keywords(text, CHAIN_WORDS),
        })

    if any(word in text for word in REGIONAL_WORDS):
        regional_bonus = float(breadth_rules.get("regional_bonus", 0))
        score += regional_bonus
        details.append({
            "industry_code": "__scope__",
            "industry": "__scope__",
            "match_type": "regional_scope_bonus",
            "keyword": "全省/省内/区域",
            "score_bonus": regional_bonus,
            "evidence": _first_context_for_keywords(text, REGIONAL_WORDS),
        })

    matched_industries = sorted(matched_terms)
    return _clamp(score, 0.0, max_score), matched_industries, _dedupe_industry_details(details)


def _context_for_keyword(text: str, keyword: str) -> str:
    match = re.search(re.escape(keyword), text)
    if not match:
        return ""
    return _evidence_context(text, match.start(), match.end())


def _first_context_for_keywords(text: str, keywords: list[str]) -> str:
    for keyword in keywords:
        match = re.search(re.escape(keyword), text)
        if match:
            return _evidence_context(text, match.start(), match.end())
    return ""


def _is_industry_code(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Z]\d{3}", value.strip()))


def _dedupe_industry_details(details: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Avoid repeating identical industry evidence in JSON output."""
    seen: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for item in details:
        key = (
            str(item.get("industry_code", "")),
            str(item.get("industry", "")),
            str(item.get("match_type", "")),
            str(item.get("keyword", "")),
        )
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(float(value), lower), upper)
