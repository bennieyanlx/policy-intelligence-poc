"""Industry parsing utilities.

The crawler/screening workbook already contains a curated ``政策方向`` column.
This module parses that column into human-readable Chinese industry tags.
No C-class industry code mapping is performed — Chinese labels are used as-is
throughout the pipeline.
"""

from __future__ import annotations

import math
import re
from typing import Any

DEFAULT_DIRECTION_SPLIT_PATTERN = r"[/／、,，;；|｜]+"
DEFAULT_EXCLUDE_TERMS = {"", "其他", "其它", "无", "无关", "不适用", "未分类"}


def parse_policy_direction(value: Any, rules: dict[str, Any] | None = None) -> list[str]:
    """Parse the spreadsheet ``政策方向`` value into Chinese industry tags.

    Examples:
        ``制造业/新型工业化/智改数转`` -> ``["制造业", "新型工业化", "智改数转"]``
        ``其他`` -> ``[]``
    """
    text = _to_clean_text(value)
    if not text:
        return []

    mapping_rules = _industry_mapping_rules(rules)
    split_pattern = mapping_rules.get("direction_split_pattern", DEFAULT_DIRECTION_SPLIT_PATTERN)
    exclude_terms = set(mapping_rules.get("exclude_terms", [])) | DEFAULT_EXCLUDE_TERMS

    terms: list[str] = []
    for raw_term in re.split(split_pattern, text):
        term = normalize_industry_term(raw_term)
        if not term or term in exclude_terms:
            continue
        if term not in terms:
            terms.append(term)
    return terms


def normalize_industry_term(value: Any) -> str:
    """Normalize a single industry tag while preserving its business meaning."""
    text = _to_clean_text(value)
    if not text:
        return ""
    text = text.replace("（", "(").replace("）", ")")
    text = re.sub(r"\s*\+\s*", "+", text)
    text = re.sub(r"\s+", "", text)
    text = text.strip(" /／、,，;；|｜")
    return text


def _industry_mapping_rules(rules: dict[str, Any] | None) -> dict[str, Any]:
    if not rules:
        return {}
    return rules.get("industry_mapping", {}) or {}


def _to_clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text
