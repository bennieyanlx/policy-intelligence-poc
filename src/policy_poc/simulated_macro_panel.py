"""Simulated macro panel generator.

Generates regression_panel.csv with simulated credit_growth and npl_rate
based on industry baselines + policy intensity effect + noise.

IMPORTANT: credit_growth and npl_rate are SIMULATED — not real observed outcomes.
The simulation formula ensures that policy_intensity has a measurable effect so
the macro model can learn the relationship, unlike pure industry fixed effects.

Simulation formula:
  normalized_intensity = (policy_intensity / max_intensity_in_panel) * 10
  credit_growth = industry_baseline_credit_growth
                  + credit_growth_beta * normalized_intensity
                  + noise
  npl_rate = industry_baseline_npl_rate
             - npl_rate_beta * normalized_intensity
             + noise
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from policy_poc.io import ensure_dir, save_json


def build_simulated_regression_panel(
    policy_panel_path: str,
    rules: dict[str, Any],
    output_dir: str,
    pmi_value: float | None = None,
) -> dict[str, Any]:
    """Generate regression_panel.csv from policy_panel.csv.

    Args:
        policy_panel_path: Path to policy_panel.csv (output of build_policy_panel).
        rules: Full rules.yaml dict (simulated_macro section).
        output_dir: Directory for output files.
        pmi_value: PMI value to use. If None, uses default from config.

    Returns dict with:
      - regression_df: the generated regression panel DataFrame
      - summary: metadata dict
      - warnings: list of warning strings
    """
    sim_rules = rules.get("simulated_macro", {})
    baselines = sim_rules.get("industry_baselines", {})
    default_baseline = sim_rules.get("default_baseline", {"credit_growth": 0.075, "npl_rate": 0.018})
    policy_effect = sim_rules.get("policy_effect", {"credit_growth_beta": 0.003, "npl_rate_beta": 0.0008})
    noise_config = sim_rules.get("noise", {"enabled": True, "credit_growth_std": 0.003, "npl_rate_std": 0.0005})
    clip_config = sim_rules.get("clip", {"credit_growth_min": 0.0, "credit_growth_max": 0.30, "npl_rate_min": 0.0, "npl_rate_max": 0.10})

    rng = np.random.default_rng(sim_rules.get("random_seed", 42))
    pmi = pmi_value if pmi_value is not None else float(sim_rules.get("default_pmi", 50.0))

    # Load policy panel
    panel_df = pd.read_csv(policy_panel_path, encoding="utf-8-sig")
    required_cols = {"period", "industry", "policy_intensity"}
    missing = required_cols - set(panel_df.columns)
    if missing:
        raise ValueError(f"policy_panel.csv 缺少必要列：{sorted(missing)}。请先运行 build-policy-panel。")

    warnings: list[str] = []
    industry_baseline_warnings: set[str] = set()

    # Compute normalized policy intensity
    max_intensity = float(panel_df["policy_intensity"].max())
    if max_intensity <= 0:
        max_intensity = 1.0

    credit_growth_beta = float(policy_effect.get("credit_growth_beta", 0.003))
    npl_rate_beta = float(policy_effect.get("npl_rate_beta", 0.0008))
    credit_growth_std = float(noise_config.get("credit_growth_std", 0.003))
    npl_rate_std = float(noise_config.get("npl_rate_std", 0.0005))
    noise_enabled = bool(noise_config.get("enabled", True))

    rows: list[dict[str, Any]] = []
    for _, row in panel_df.iterrows():
        period = row["period"]
        industry = str(row["industry"])
        raw_intensity = float(row["policy_intensity"])

        # Normalize to [0, 10]
        normalized_intensity = (raw_intensity / max_intensity) * 10.0
        normalized_intensity = max(0.0, min(10.0, normalized_intensity))

        # Get industry baseline or default
        baseline = baselines.get(industry)
        if baseline is None:
            baseline = default_baseline
            if industry not in industry_baseline_warnings:
                warnings.append(f"行业「{industry}」未配置 baseline，使用默认值 (credit_growth={default_baseline['credit_growth']}, npl_rate={default_baseline['npl_rate']})。")
                industry_baseline_warnings.add(industry)

        base_cg = float(baseline["credit_growth"])
        base_nr = float(baseline["npl_rate"])

        # Simulate
        noise_cg = rng.normal(0, credit_growth_std) if noise_enabled else 0.0
        noise_nr = rng.normal(0, npl_rate_std) if noise_enabled else 0.0

        credit_growth = base_cg + credit_growth_beta * normalized_intensity + noise_cg
        npl_rate = base_nr - npl_rate_beta * normalized_intensity + noise_nr

        # Clip
        credit_growth = max(float(clip_config.get("credit_growth_min", 0)), min(float(clip_config.get("credit_growth_max", 0.30)), credit_growth))
        npl_rate = max(float(clip_config.get("npl_rate_min", 0)), min(float(clip_config.get("npl_rate_max", 0.10)), npl_rate))

        rows.append({
            "period": period,
            "industry": industry,
            "policy_intensity": round(raw_intensity, 4),
            "normalized_policy_intensity": round(normalized_intensity, 4),
            "pmi": pmi,
            "credit_growth": round(credit_growth, 6),
            "npl_rate": round(npl_rate, 6),
        })

    regression_df = pd.DataFrame(rows)

    # Summary
    summary = {
        "source_policy_panel": policy_panel_path,
        "n_rows": len(regression_df),
        "n_periods": int(regression_df["period"].nunique()),
        "n_industries": int(regression_df["industry"].nunique()),
        "industries": sorted(regression_df["industry"].unique().tolist()),
        "pmi_value": pmi,
        "max_policy_intensity": round(max_intensity, 4),
        "credit_growth_beta": credit_growth_beta,
        "npl_rate_beta": npl_rate_beta,
        "noise_enabled": noise_enabled,
        "credit_growth_stats": {
            "mean": round(float(regression_df["credit_growth"].mean()), 6),
            "std": round(float(regression_df["credit_growth"].std()), 6),
            "min": round(float(regression_df["credit_growth"].min()), 6),
            "max": round(float(regression_df["credit_growth"].max()), 6),
        },
        "npl_rate_stats": {
            "mean": round(float(regression_df["npl_rate"].mean()), 6),
            "std": round(float(regression_df["npl_rate"].std()), 6),
            "min": round(float(regression_df["npl_rate"].min()), 6),
            "max": round(float(regression_df["npl_rate"].max()), 6),
        },
        "default_baseline_applied_for": sorted(industry_baseline_warnings),
        "warnings": warnings,
        "simulation_formula": (
            "normalized_intensity = (policy_intensity / max_intensity) * 10; "
            "credit_growth = industry_baseline_cg + credit_growth_beta * normalized_intensity + noise; "
            "npl_rate = industry_baseline_nr - npl_rate_beta * normalized_intensity + noise"
        ),
        "data_note": "credit_growth 和 npl_rate 是基于行业基线 + 政策效应 + 噪声模拟生成的，并非真实观测结果。",
    }

    return {
        "regression_df": regression_df,
        "summary": summary,
        "warnings": warnings,
    }


def save_simulated_regression_panel(
    result: dict[str, Any],
    output_dir: str,
    panel_filename: str = "regression_panel.csv",
    summary_filename: str = "simulated_macro_panel_summary.json",
) -> dict[str, str]:
    """Save simulated regression panel artifacts."""
    out = ensure_dir(output_dir)

    panel_path = out / panel_filename
    summary_path = out / summary_filename

    result["regression_df"].to_csv(panel_path, index=False, encoding="utf-8-sig")
    save_json(result["summary"], summary_path)

    return {
        "regression_panel_csv": str(panel_path),
        "summary_json": str(summary_path),
    }
