"""Integration test — run the full PoC pipeline in a temporary directory."""

from __future__ import annotations

import tempfile
from pathlib import Path

import yaml

from policy_poc.pipeline import run_policy_analysis_poc


def _make_temp_settings(output_dir: str) -> dict:
    """Build a minimal settings dict pointing to a temp output dir."""
    return {
        "project": {"name": "policy-intelligence-poc", "version": "0.1.0"},
        "runtime": {"random_seed": 42},
        "paths": {
            "raw_data_dir": "data/raw",
            "processed_data_dir": "data/processed",
            "sample_data_dir": "data/samples",
            "output_dir": output_dir,
        },
        "logging": {"level": "INFO"},
    }


def test_pipeline_runs_end_to_end():
    """Run the full pipeline with temp output and verify key outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Write temp settings.yaml so output goes to tmpdir
        settings = _make_temp_settings(tmpdir)
        settings_path = Path(tmpdir) / "settings.yaml"
        with open(settings_path, "w", encoding="utf-8") as f:
            yaml.dump(settings, f)

        # Run pipeline
        result = run_policy_analysis_poc(
            config_path=str(settings_path),
            rules_path="configs/rules.yaml",
        )

        # ---- Assertions ----
        assert result is not None

        # policy_score present
        ps = result["policy_score"]
        assert ps.normalized_score > 0
        assert 0 <= ps.normalized_score <= 10

        # macro_prediction present
        mp = result["macro_prediction"]
        assert mp.predicted_credit_growth > 0
        assert mp.predicted_npl_rate > 0

        # features and strategies DataFrames
        features = result["features_df"]
        strategies = result["strategies_df"]
        assert len(features) > 0
        assert len(strategies) > 0

        # At least one strong_positive customer
        sp_count = (features["segment"] == "strong_positive").sum()
        assert sp_count >= 1, f"Expected >=1 strong_positive, got {sp_count}"

        # 东方电气 (C001) should be in features
        dongfang = features[features["customer_name"].str.contains("东方电气")]
        assert len(dongfang) >= 1, "东方电气 should be in customer features"

        # Summary dict
        summary = result["summary"]
        assert "policy_score" in summary
        assert "macro_prediction" in summary
        assert "customer_summary" in summary

        # Output files exist
        out = Path(tmpdir)
        assert (out / "policy_score.json").exists()
        assert (out / "macro_prediction.json").exists()
        assert (out / "customer_features.csv").exists()
        assert (out / "credit_strategies.csv").exists()
        assert (out / "summary.json").exists()
        assert (out / "report.md").exists()

        # Markdown report is non-empty
        report_text = (out / "report.md").read_text(encoding="utf-8")
        assert len(report_text) > 500
        assert "政策评分" in report_text
        assert "宏观预测" in report_text
        assert "重要声明" in report_text
