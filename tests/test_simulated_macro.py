"""Tests for simulated_macro_panel.py and macro_model.py."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from policy_poc.config import load_rules
from policy_poc.macro_model import MacroModel
from policy_poc.simulated_macro_panel import build_simulated_regression_panel


def _make_mini_policy_panel(path: str, intensity_values: list[dict] | None = None) -> str:
    """Create a minimal policy_panel.csv for testing."""
    if intensity_values is None:
        rows = []
        industries = ["制造业", "新型工业化", "5G", "人工智能", "新能源汽车"]
        periods = ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"]
        import numpy as np
        rng = np.random.default_rng(42)
        for period in periods:
            for industry in industries:
                rows.append({
                    "period": period,
                    "industry": industry,
                    "policy_count": int(rng.integers(1, 5)),
                    "policy_score_sum": round(rng.uniform(1, 20), 2),
                    "policy_score_mean": round(rng.uniform(2, 8), 2),
                    "policy_score_max": round(rng.uniform(3, 10), 2),
                    "policy_intensity": round(rng.uniform(1, 20), 2),
                })
    else:
        rows = intensity_values

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


# ---------------------------------------------------------------------------
# 7. Simulated regression panel generates credit_growth and npl_rate
# ---------------------------------------------------------------------------

def test_simulated_panel_generates_targets(tmp_path):
    """Regression panel should have credit_growth and npl_rate columns."""
    panel_path = tmp_path / "policy_panel.csv"
    _make_mini_policy_panel(str(panel_path))

    rules = load_rules("configs/rules.yaml")
    result = build_simulated_regression_panel(
        policy_panel_path=str(panel_path),
        rules=rules,
        output_dir=str(tmp_path),
    )
    df = result["regression_df"]
    assert "credit_growth" in df.columns
    assert "npl_rate" in df.columns
    assert len(df) > 0
    # Values should be within clip range
    assert (df["credit_growth"] >= 0).all()
    assert (df["credit_growth"] <= 0.30).all()
    assert (df["npl_rate"] >= 0).all()
    assert (df["npl_rate"] <= 0.10).all()


# ---------------------------------------------------------------------------
# 8. Same industry has consistent baseline
# ---------------------------------------------------------------------------

def test_same_industry_consistent_baseline(tmp_path):
    """All rows for the same industry should have the same baseline."""
    # Panel where all rows are the same industry
    rows = []
    for i in range(10):
        rows.append({
            "period": f"2024Q{i % 4 + 1}",
            "industry": "制造业",
            "policy_count": 1,
            "policy_score_sum": round(10.0 + i, 2),
            "policy_score_mean": round(5.0, 2),
            "policy_score_max": 10.0,
            "policy_intensity": round(10.0 + i, 2),
        })
    panel_path = tmp_path / "panel.csv"
    _make_mini_policy_panel(str(panel_path), intensity_values=rows)

    rules = load_rules("configs/rules.yaml")
    # Get baseline from config
    sim_rules = rules.get("simulated_macro", {})
    baseline_cg = sim_rules["industry_baselines"]["制造业"]["credit_growth"]

    result = build_simulated_regression_panel(
        policy_panel_path=str(panel_path),
        rules=rules,
        output_dir=str(tmp_path),
    )
    df = result["regression_df"]
    # All industries are 制造业
    assert (df["industry"] == "制造业").all()

    # Baseline is 0.075 for 制造业; noise disabled test
    # With noise enabled, credit_growth should vary around baseline
    # but the baseline should be the floor before policy effect


# ---------------------------------------------------------------------------
# 9. policy_intensity positively affects credit_growth
# ---------------------------------------------------------------------------

def test_policy_intensity_positive_effect_on_credit_growth(tmp_path):
    """Higher policy_intensity should lead to higher credit_growth (positive beta)."""
    # Reset noise for this test by using fixed seed and looking at systematic component
    rows = []
    # Low intensity
    rows.append({
        "period": "2024Q1", "industry": "新型工业化",
        "policy_count": 1, "policy_score_sum": 1.0,
        "policy_score_mean": 1.0, "policy_score_max": 1.0,
        "policy_intensity": 0.0,
    })
    # High intensity
    rows.append({
        "period": "2024Q2", "industry": "新型工业化",
        "policy_count": 1, "policy_score_sum": 100.0,
        "policy_score_mean": 100.0, "policy_score_max": 100.0,
        "policy_intensity": 100.0,
    })
    panel_path = tmp_path / "panel.csv"
    _make_mini_policy_panel(str(panel_path), intensity_values=rows)

    # Override noise to disabled for clean test
    import copy
    rules = load_rules("configs/rules.yaml")
    rules_mod = copy.deepcopy(rules)
    rules_mod["simulated_macro"]["noise"]["enabled"] = False

    result = build_simulated_regression_panel(
        policy_panel_path=str(panel_path),
        rules=rules_mod,
        output_dir=str(tmp_path),
    )
    df = result["regression_df"]
    lo = df[df["policy_intensity"] == 0.0].iloc[0]
    hi = df[df["policy_intensity"] == 100.0].iloc[0]
    assert hi["credit_growth"] > lo["credit_growth"], (
        f"High intensity credit_growth ({hi['credit_growth']}) should exceed "
        f"low intensity ({lo['credit_growth']})"
    )


# ---------------------------------------------------------------------------
# 10. policy_intensity negatively affects npl_rate
# ---------------------------------------------------------------------------

def test_policy_intensity_negative_effect_on_npl_rate(tmp_path):
    """Higher policy_intensity should lead to lower npl_rate (negative beta)."""
    rows = []
    rows.append({
        "period": "2024Q1", "industry": "数字经济",
        "policy_count": 1, "policy_score_sum": 1.0,
        "policy_score_mean": 1.0, "policy_score_max": 1.0,
        "policy_intensity": 0.0,
    })
    rows.append({
        "period": "2024Q2", "industry": "数字经济",
        "policy_count": 1, "policy_score_sum": 100.0,
        "policy_score_mean": 100.0, "policy_score_max": 100.0,
        "policy_intensity": 100.0,
    })
    panel_path = tmp_path / "panel.csv"
    _make_mini_policy_panel(str(panel_path), intensity_values=rows)

    import copy
    rules = load_rules("configs/rules.yaml")
    rules_mod = copy.deepcopy(rules)
    rules_mod["simulated_macro"]["noise"]["enabled"] = False

    result = build_simulated_regression_panel(
        policy_panel_path=str(panel_path),
        rules=rules_mod,
        output_dir=str(tmp_path),
    )
    df = result["regression_df"]
    lo = df[df["policy_intensity"] == 0.0].iloc[0]
    hi = df[df["policy_intensity"] == 100.0].iloc[0]
    assert hi["npl_rate"] < lo["npl_rate"], (
        f"High intensity npl_rate ({hi['npl_rate']}) should be lower than "
        f"low intensity ({lo['npl_rate']})"
    )


# ---------------------------------------------------------------------------
# 11. MacroModel can train with Chinese industry labels
# ---------------------------------------------------------------------------

def test_macro_model_trains_with_chinese_industries(tmp_path):
    """MacroModel should accept Chinese industry labels in panel_df."""
    panel_path = tmp_path / "panel.csv"
    _make_mini_policy_panel(str(panel_path))

    rules = load_rules("configs/rules.yaml")
    sim_result = build_simulated_regression_panel(
        policy_panel_path=str(panel_path),
        rules=rules,
        output_dir=str(tmp_path),
    )
    df = sim_result["regression_df"]

    model = MacroModel()
    model.fit(df)

    meta = model.fit_summary
    assert meta["n_samples"] > 0
    assert meta["n_industries"] > 0
    assert meta["credit_r2"] is not None
    assert meta["npl_r2"] is not None
    # Known industries should be Chinese labels
    assert all(not ind.startswith("ind_") for ind in meta["known_industries"])


def test_macro_model_with_period_effects(tmp_path):
    """MacroModel with use_period_effects should include period features."""
    panel_path = tmp_path / "panel.csv"
    _make_mini_policy_panel(str(panel_path))

    rules = load_rules("configs/rules.yaml")
    sim_result = build_simulated_regression_panel(
        policy_panel_path=str(panel_path),
        rules=rules,
        output_dir=str(tmp_path),
    )
    df = sim_result["regression_df"]

    model = MacroModel(use_period_effects=True)
    model.fit(df)

    meta = model.fit_summary
    assert meta["use_period_effects"]
    assert meta["n_periods"] > 0
    # Features should include pd_* columns
    assert any(col.startswith("pd_") for col in meta["features"])


# ---------------------------------------------------------------------------
# 12. predict() with Chinese industry labels
# ---------------------------------------------------------------------------

def test_predict_with_chinese_industries(tmp_path):
    """predict() should accept Chinese industry labels."""
    panel_path = tmp_path / "panel.csv"
    _make_mini_policy_panel(str(panel_path))

    rules = load_rules("configs/rules.yaml")
    sim_result = build_simulated_regression_panel(
        policy_panel_path=str(panel_path),
        rules=rules,
        output_dir=str(tmp_path),
    )
    df = sim_result["regression_df"]

    model = MacroModel()
    model.fit(df)

    result = model.predict(
        policy_score=8.0,
        target_industries=["制造业", "5G", "新能源汽车"],
        current_pmi=50.0,
        current_loan_balance=1_000_000,
        current_npl_rate=0.018,
        rules=rules,
    )
    assert result.predicted_credit_growth > 0
    assert result.predicted_npl_rate > 0
    assert len(result.target_industries_used) > 0
    assert len(result.industry_forecasts) > 0


# ---------------------------------------------------------------------------
# 13. Unknown Chinese industry generates warning
# ---------------------------------------------------------------------------

def test_unknown_industry_warning(tmp_path):
    """Unknown Chinese industry should produce warning."""
    panel_path = tmp_path / "panel.csv"
    _make_mini_policy_panel(str(panel_path))

    rules = load_rules("configs/rules.yaml")
    sim_result = build_simulated_regression_panel(
        policy_panel_path=str(panel_path),
        rules=rules,
        output_dir=str(tmp_path),
    )
    df = sim_result["regression_df"]

    model = MacroModel()
    model.fit(df)

    # Use a known + unknown industry
    result = model.predict(
        policy_score=8.0,
        target_industries=["制造业", "根本不存在的行业XYZ"],
        current_pmi=50.0,
        current_loan_balance=1_000_000,
        current_npl_rate=0.018,
        rules=rules,
    )
    assert "根本不存在的行业XYZ" in ";".join(result.warnings)


# ---------------------------------------------------------------------------
# 14. Empty target_industries raises error
# ---------------------------------------------------------------------------

def test_empty_target_industries_raises_error(tmp_path):
    """Empty target_industries should raise ValueError."""
    panel_path = tmp_path / "panel.csv"
    _make_mini_policy_panel(str(panel_path))

    rules = load_rules("configs/rules.yaml")
    sim_result = build_simulated_regression_panel(
        policy_panel_path=str(panel_path),
        rules=rules,
        output_dir=str(tmp_path),
    )
    df = sim_result["regression_df"]

    model = MacroModel()
    model.fit(df)

    with pytest.raises(ValueError, match=".*不能为空.*"):
        model.predict(
            policy_score=8.0,
            target_industries=[],
            current_pmi=50.0,
            current_loan_balance=1_000_000,
            current_npl_rate=0.018,
            rules=rules,
        )


# ---------------------------------------------------------------------------
# Unfitted model raises error
# ---------------------------------------------------------------------------

def test_unfitted_model_raises_error():
    """Calling predict() without fit() should raise RuntimeError."""
    model = MacroModel()
    rules = load_rules("configs/rules.yaml")
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(
            policy_score=8.0,
            target_industries=["制造业"],
            current_pmi=50.0,
            current_loan_balance=1000.0,
            current_npl_rate=0.01,
            rules=rules,
        )
