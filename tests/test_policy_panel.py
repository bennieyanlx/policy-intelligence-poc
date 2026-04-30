"""Tests for policy_panel.py — policy panel construction from Excel."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest
import yaml

from policy_poc.config import load_rules
from policy_poc.industry_resolver import parse_policy_direction
from policy_poc.policy_panel import (
    _clean_industries,
    _date_to_period,
    _looks_like_date,
    _resolve_period,
    build_policy_panel,
)
from policy_poc.policy_dataset import load_policy_documents_from_excel


def _make_mini_excel(df: pd.DataFrame, path: str, sheet_name: str = "截图筛选结果_含原文") -> None:
    """Save a DataFrame as a mini xlsx for testing."""
    df.to_excel(path, sheet_name=sheet_name, index=False)


# ---------------------------------------------------------------------------
# 1. Keep only "保留" policies
# ---------------------------------------------------------------------------

def test_load_only_retained_policies(tmp_path):
    """Only rows with 筛选结论 == 保留 should be loaded."""
    excel_path = tmp_path / "test.xlsx"
    df = pd.DataFrame({
        "标题": ["政策A", "政策B", "政策C"],
        "筛选结论": ["保留", "剔除", "保留"],
        "原文全文_截断": ["正文A", "正文B", "正文C"],
        "政策方向": ["制造业", "数字经济", "装备制造"],
    })
    _make_mini_excel(df, str(excel_path))

    rules = load_rules("configs/rules.yaml")
    docs = load_policy_documents_from_excel(str(excel_path), rules=rules)
    assert len(docs) == 2
    assert all(doc.metadata["screening_decision"] == "保留" for doc in docs)


# ---------------------------------------------------------------------------
# 2. "其他" is excluded from industry labels
# ---------------------------------------------------------------------------

def test_exclude_other_from_industry():
    """政策方向中的 '其他' should be excluded."""
    tags = parse_policy_direction("制造业/其他/新型工业化")
    assert "其他" not in tags
    assert "制造业" in tags
    assert "新型工业化" in tags


def test_exclude_others():
    """All excluded terms should be filtered."""
    for term in ["其他", "其它", "无", "未分类"]:
        tags = parse_policy_direction(f"制造业/{term}/5G")
        assert term not in tags, f"{term} should be excluded"


# ---------------------------------------------------------------------------
# 3. No C-class industry code mapping
# ---------------------------------------------------------------------------

def test_no_c_class_code_mapping():
    """Chinese industry labels are NOT mapped to C-codes."""
    tags = parse_policy_direction("制造业/新型工业化/数字经済/5G/人工智能")
    for tag in tags:
        import re
        assert not re.fullmatch(r"[A-Z]\d{3}", tag), f"Tag '{tag}' looks like a C-code"


def test_industry_labels_are_chinese():
    """All industry labels should be Chinese text (no C-codes)."""
    rules = load_rules("configs/rules.yaml")
    excel_path = (
        Path(__file__).parent.parent / "data/raw/sichuan_policy_files_filtered_by_original_text.xlsx"
    )

    # Skip if no real Excel
    if not excel_path.exists():
        pytest.skip("Real Excel not available")

    docs = load_policy_documents_from_excel(str(excel_path), rules=rules)
    import re
    for doc in docs:
        for tag in doc.industry:
            assert not re.fullmatch(r"[A-Z]\d{3}", tag), f"Industry tag '{tag}' looks like a C-code"


# ---------------------------------------------------------------------------
# 4. Policy panel can be aggregated by period x industry
# ---------------------------------------------------------------------------

def test_policy_panel_period_industry_aggregation(tmp_path):
    """Build policy panel and verify period × industry aggregation."""
    excel_path = tmp_path / "test.xlsx"
    df = pd.DataFrame({
        "标题": ["政策1", "政策2", "政策3"],
        "筛选结论": ["保留", "保留", "保留"],
        "原文全文_截断": [
            "大力支持制造业发展，给予补贴3.5%",
            "鼓励新型工业化推进",
            "促进装备制造和制造业协同发展",
        ],
        "政策方向": ["制造业", "新型工业化", "制造业/装备制造"],
        "发布日期": ["2024-03-15", "2024-06-20", "2024-09-10"],
    })
    _make_mini_excel(df, str(excel_path))

    rules = load_rules("configs/rules.yaml")
    result = build_policy_panel(
        excel_path=str(excel_path),
        rules=rules,
        output_dir=str(tmp_path),
        freq="quarter",
        intensity_method="score_sum",
    )
    panel = result["panel_df"]
    # Should have rows grouped by period × industry
    assert len(panel) > 0
    assert "period" in panel.columns
    assert "industry" in panel.columns
    assert "policy_intensity" in panel.columns
    # Each row should be a unique period-industry combination
    assert panel.groupby(["period", "industry"]).ngroups == len(panel)


# ---------------------------------------------------------------------------
# 5. --default-period works when no date column
# ---------------------------------------------------------------------------

def test_policy_panel_with_default_period(tmp_path):
    """When no date column exists, --default-period should be used."""
    excel_path = tmp_path / "test.xlsx"
    df = pd.DataFrame({
        "标题": ["政策1", "政策2"],
        "筛选结论": ["保留", "保留"],
        "原文全文_截断": ["支持制造业发展", "推动数字经济发展"],
        "政策方向": ["制造业", "数字经济"],
        # No date column
    })
    _make_mini_excel(df, str(excel_path))

    rules = load_rules("configs/rules.yaml")
    result = build_policy_panel(
        excel_path=str(excel_path),
        rules=rules,
        output_dir=str(tmp_path),
        freq="quarter",
        intensity_method="score_sum",
        default_period="2024Q1",
    )
    panel = result["panel_df"]
    assert all(panel["period"] == "2024Q1")


# ---------------------------------------------------------------------------
# 6. Error when no date and no --default-period
# ---------------------------------------------------------------------------

def test_policy_panel_error_without_date_or_default(tmp_path):
    """When no date column and no --default-period, should raise error."""
    excel_path = tmp_path / "test.xlsx"
    df = pd.DataFrame({
        "标题": ["政策1"],
        "筛选结论": ["保留"],
        "原文全文_截断": ["支持制造业发展"],
        "政策方向": ["制造业"],
        # No date column at all
    })
    _make_mini_excel(df, str(excel_path))

    rules = load_rules("configs/rules.yaml")
    with pytest.raises(ValueError, match=".*日期.*default.*"):
        build_policy_panel(
            excel_path=str(excel_path),
            rules=rules,
            output_dir=str(tmp_path),
            freq="quarter",
            intensity_method="score_sum",
            default_period=None,
        )


# ---------------------------------------------------------------------------
# Helper tests
# ---------------------------------------------------------------------------

def test_date_to_period_quarter():
    assert _date_to_period("2024-03-15", "quarter") == "2024Q1"
    assert _date_to_period("2024-06-20", "quarter") == "2024Q2"
    assert _date_to_period("2024-12-01", "quarter") == "2024Q4"


def test_date_to_period_month():
    assert _date_to_period("2024-03-15", "month") == "2024-03"
    assert _date_to_period("2024-12-01", "month") == "2024-12"


def test_looks_like_date():
    assert _looks_like_date("2024-03-15")
    assert _looks_like_date("2024/03/15")
    assert not _looks_like_date("")
    assert not _looks_like_date("not a date")


def test_clean_industries():
    assert _clean_industries(["制造业", "其他", "其它", "无", "未分类", ""]) == ["制造业"]
    assert _clean_industries(["5G", "人工智能"]) == ["5G", "人工智能"]
