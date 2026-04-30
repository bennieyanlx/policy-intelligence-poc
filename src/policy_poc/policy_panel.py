"""Policy panel construction module.

Builds a policy_panel.csv from a screened Excel workbook:

  Real policy Excel
    -> keep only screening decision == "保留"
    -> score each policy text with policy_scoring
    -> extract Chinese industry labels from 政策方向
    -> aggregate by period × industry
    -> output policy_panel.csv

Fields: period, industry, policy_count, policy_score_sum, policy_score_mean,
        policy_score_max, policy_intensity
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from policy_poc.config import load_rules
from policy_poc.io import ensure_dir, save_json
from policy_poc.industry_resolver import parse_policy_direction
from policy_poc.policy_dataset import load_policy_documents_from_excel
from policy_poc.policy_scoring import score_policy

# Date column candidates, checked in order.
DATE_COLUMN_CANDIDATES = [
    "发布日期", "成文日期", "日期", "发布时间", "政策发布日期",
    "列表日期",
    "time", "date", "publish_date",
]


def build_policy_panel(
    excel_path: str,
    rules: dict[str, Any],
    output_dir: str,
    freq: str = "quarter",
    intensity_method: str = "score_sum",
    default_period: str | None = None,
    restrict_industries: bool = False,
) -> dict[str, Any]:
    """Build a policy panel from a screened Excel workbook.

    Flow:
    1. Load retained (筛选结论 == 保留) policies from Excel.
    2. Score each policy.
    3. Extract Chinese industry labels per policy.
    4. Determine period from date columns or default_period.
    5. Explode multi-industry policies into separate rows.
    6. Aggregate by period × industry.

    Returns dict with:
      - panel_df: aggregated policy panel DataFrame
      - events_df: scored individual policy events
      - extra_industries_df: industries outside allowed list
      - summary: dict with counts and config
    """
    panel_rules = rules.get("policy_panel", {})
    allowed = set(panel_rules.get("allowed_industries", []))

    # 1. Load retained policies
    docs = load_policy_documents_from_excel(excel_path=excel_path, rules=rules)

    if not docs:
        raise ValueError("没有找到筛选结论为 保留 的政策文本。")

    # 2-3. Score each policy + extract industries
    events: list[dict[str, Any]] = []
    all_extra_industries: dict[str, int] = {}

    for doc in docs:
        score = score_policy(doc, rules)
        # Use doc.industry (parsed from 政策方向) directly — no C-code mapping.
        industries = _clean_industries(doc.industry)

        if not industries:
            continue

        period = _resolve_period(doc, freq=freq, default_period=default_period)
        if period is None:
            continue

        for ind in industries:
            is_allowed = ind in allowed or not allowed
            if not is_allowed:
                all_extra_industries[ind] = all_extra_industries.get(ind, 0) + 1

            events.append({
                "policy_id": doc.policy_id,
                "title": doc.title,
                "period": period,
                "industry": ind,
                "normalized_score": score.normalized_score,
                "tone_score": score.tone_score,
                "tool_score": score.tool_score,
                "breadth_score": score.breadth_score,
                "effective_date": doc.effective_date,
                "source_url": doc.source_url,
                "in_allowed_list": is_allowed,
                "screening_decision": doc.metadata.get("screening_decision", ""),
            })

    if not events:
        raise ValueError("未能从保留政策中提取任何有效的 period × industry 事件。")

    events_df = pd.DataFrame(events)

    # Restrict to allowed industries only if user requested
    if restrict_industries and allowed:
        events_df = events_df[events_df["in_allowed_list"]].copy()

    # 4. Aggregate by period × industry
    group_cols = ["period", "industry"]
    agg_df = (
        events_df
        .groupby(group_cols, as_index=False)
        .agg(
            policy_count=("policy_id", "count"),
            policy_score_sum=("normalized_score", "sum"),
            policy_score_mean=("normalized_score", "mean"),
            policy_score_max=("normalized_score", "max"),
        )
    )

    # Determine policy_intensity based on method
    method_map = {
        "score_sum": "policy_score_sum",
        "score_mean": "policy_score_mean",
        "score_max": "policy_score_max",
    }
    intensity_col = method_map.get(intensity_method, "policy_score_sum")
    agg_df["policy_intensity"] = agg_df[intensity_col]

    # Round for readability
    for col in ["policy_score_mean", "policy_score_max", "policy_intensity"]:
        if col in agg_df.columns:
            agg_df[col] = agg_df[col].round(4)

    # Extra industries
    extra_industries_df = pd.DataFrame(
        [{"industry": ind, "count": cnt} for ind, cnt in sorted(all_extra_industries.items())]
    ) if all_extra_industries else pd.DataFrame(columns=["industry", "count"])

    # Summary
    summary = {
        "source_excel": excel_path,
        "freq": freq,
        "intensity_method": intensity_method,
        "default_period": default_period,
        "retained_policy_count": len(docs),
        "scored_event_count": len(events_df),
        "panel_period_count": int(agg_df["period"].nunique()),
        "panel_industry_count": int(agg_df["industry"].nunique()),
        "extra_industry_count": int(len(all_extra_industries)),
        "extra_industries": sorted(all_extra_industries.keys()),
        "intensity_range": {
            "min": float(agg_df["policy_intensity"].min()),
            "max": float(agg_df["policy_intensity"].max()),
        },
        "data_note": (
            "政策文本和评分来自真实Excel数据；"
            "行业标签来自 政策方向 列（不映射为C类代码）；"
            "policy_intensity 基于真实政策文本评分聚合。"
        ),
    }

    return {
        "panel_df": agg_df,
        "events_df": events_df,
        "extra_industries_df": extra_industries_df,
        "summary": summary,
    }


def save_policy_panel(
    result: dict[str, Any],
    output_dir: str,
    panel_filename: str = "policy_panel.csv",
    events_filename: str = "scored_policy_events.csv",
    extra_industries_filename: str = "extra_industries.csv",
    summary_filename: str = "policy_panel_summary.json",
) -> dict[str, str]:
    """Save policy panel artifacts to output_dir."""
    out = ensure_dir(output_dir)

    panel_path = out / panel_filename
    events_path = out / events_filename
    extra_path = out / extra_industries_filename
    summary_path = out / summary_filename

    result["panel_df"].to_csv(panel_path, index=False, encoding="utf-8-sig")
    result["events_df"].to_csv(events_path, index=False, encoding="utf-8-sig")
    result["extra_industries_df"].to_csv(extra_path, index=False, encoding="utf-8-sig")
    save_json(result["summary"], summary_path)

    return {
        "panel_csv": str(panel_path),
        "events_csv": str(events_path),
        "extra_industries_csv": str(extra_path),
        "summary_json": str(summary_path),
    }


def _clean_industries(industry_list: list[str]) -> list[str]:
    """Filter out excluded terms and empty strings from industry labels."""
    exclude = {"其他", "其它", "无", "未分类", ""}
    return [ind.strip() for ind in industry_list if ind.strip() not in exclude]


def _resolve_period(
    doc: Any,
    freq: str,
    default_period: str | None = None,
) -> str | None:
    """Determine the period for a policy document.

    Tries to parse a date from doc.effective_date or doc.metadata fields.
    If no date is found and default_period is provided, uses that.
    Raises ValueError if no date and no default_period.
    """
    # Try effective_date first
    date_str = _extract_date_from_doc(doc)
    if date_str:
        return _date_to_period(date_str, freq)

    if default_period:
        return default_period

    raise ValueError(
        f"政策 {doc.policy_id} ({doc.title[:40]}...) 缺少日期列，"
        f"且未提供 --default-period 参数。"
    )


def _extract_date_from_doc(doc: Any) -> str | None:
    """Try to extract a date string from doc fields."""
    # effective_date
    if doc.effective_date and _looks_like_date(doc.effective_date):
        return doc.effective_date

    # metadata fields
    meta = doc.metadata or {}
    for key in DATE_COLUMN_CANDIDATES:
        val = meta.get(key, "")
        if val and _looks_like_date(str(val)):
            return str(val)

    return None


def _looks_like_date(text: str) -> bool:
    """Check if text looks like a parseable date."""
    import re
    text = str(text).strip()
    return bool(re.search(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}", text))


def _date_to_period(date_str: str, freq: str) -> str:
    """Convert a date string to a period label."""
    import re
    text = str(date_str).strip()

    # Try YYYY-MM-DD or YYYY/MM/DD
    m = re.match(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if freq == "quarter":
            q = (month - 1) // 3 + 1
            return f"{year}Q{q}"
        elif freq == "month":
            return f"{year}-{month:02d}"
        else:
            return f"{year}"

    # Try YYYY年MM月DD日
    m = re.match(r"(\d{4})年(\d{1,2})月(\d{1,2})日", text)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if freq == "quarter":
            q = (month - 1) // 3 + 1
            return f"{year}Q{q}"
        elif freq == "month":
            return f"{year}-{month:02d}"
        else:
            return f"{year}"

    # Fallback: just the year
    m = re.match(r"(\d{4})", text)
    if m:
        year = int(m.group(1))
        if freq == "quarter":
            return f"{year}Q1"
        else:
            return str(year)

    return ""
