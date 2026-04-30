"""CLI entry point — Typer commands for running the PoC pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from policy_poc.config import load_rules, load_settings
from policy_poc.policy_dataset import DEFAULT_SHEET_NAME, load_policy_documents_from_excel
from policy_poc.pipeline import run_policy_analysis_poc, run_policy_dataset_scoring

app = typer.Typer(name="policy-poc")
console = Console()


@app.command()
def analyze(
    config: str = typer.Option("configs/settings.yaml", "--config", "-c", help="Path to settings.yaml"),
    rules: str = typer.Option("configs/rules.yaml", "--rules", "-r", help="Path to rules.yaml"),
) -> None:
    """Run the full PoC pipeline with synthetic policy data."""
    result = run_policy_analysis_poc(config_path=config, rules_path=rules)
    _print_analysis_summary(result)


@app.command("score-excel")
def score_excel(
    excel: str = typer.Option(..., "--excel", "-x", help="筛选结果 xlsx 文件路径"),
    sheet: str = typer.Option(DEFAULT_SHEET_NAME, "--sheet", "-s", help="包含 原文全文_截断/筛选结论/政策方向 的 sheet"),
    keep_value: str = typer.Option("保留", "--keep-value", help="筛选结论中表示有效数据的取值"),
    config: str = typer.Option("configs/settings.yaml", "--config", "-c", help="Path to settings.yaml"),
    rules: str = typer.Option("configs/rules.yaml", "--rules", "-r", help="Path to rules.yaml"),
    output_dir: str | None = typer.Option(None, "--output-dir", "-o", help="输出目录，默认读取 settings.yaml"),
) -> None:
    """Load screened Excel data, keep only 保留 rows, and score all policies."""
    result = run_policy_dataset_scoring(
        excel_path=excel,
        config_path=config,
        rules_path=rules,
        sheet_name=sheet,
        keep_value=keep_value,
        output_dir=output_dir,
    )

    summary = result["summary"]
    console.print("\n[bold green]=== Excel Policy Scoring Complete ===[/bold green]")
    console.print(f"  Valid policies : {summary['valid_policy_count']}")
    console.print(f"  Average score  : {summary['average_score']}/10")
    console.print(f"  Output dir     : {Path(result['output_dir']).resolve()}")
    console.print("\n[bold]Output files:[/bold]")
    console.print(f"  {result['dataset_paths']['csv']}")
    console.print(f"  {result['dataset_paths']['jsonl']}")
    console.print(f"  {result['scores_csv_path']}")
    console.print(f"  {result['scores_jsonl_path']}")
    console.print(f"  {result['detailed_json_path']}")

    table = Table(title="行业标签分布（来自 政策方向，已剔除 其他）")
    table.add_column("Industry")
    table.add_column("Count", justify="right")
    for industry, count in list(summary["industry_counts"].items())[:15]:
        table.add_row(industry, str(count))
    console.print(table)
    console.print("  [dim]行业使用中文标签，不映射为C类行业代码[/dim]")


@app.command("analyze-excel")
def analyze_excel(
    excel: str = typer.Option(..., "--excel", "-x", help="筛选结果 xlsx 文件路径"),
    policy_index: int = typer.Option(0, "--policy-index", "-i", help="有效政策列表中的 0-based 序号"),
    sheet: str = typer.Option(DEFAULT_SHEET_NAME, "--sheet", "-s", help="包含 原文全文_截断/筛选结论/政策方向 的 sheet"),
    keep_value: str = typer.Option("保留", "--keep-value", help="筛选结论中表示有效数据的取值"),
    config: str = typer.Option("configs/settings.yaml", "--config", "-c", help="Path to settings.yaml"),
    rules: str = typer.Option("configs/rules.yaml", "--rules", "-r", help="Path to rules.yaml"),
) -> None:
    """Run the full PoC pipeline for one retained policy from the Excel workbook."""
    rules_dict = load_rules(rules)
    docs = load_policy_documents_from_excel(
        excel_path=excel,
        sheet_name=sheet,
        keep_value=keep_value,
        rules=rules_dict,
    )
    if not docs:
        raise typer.BadParameter("没有找到筛选结论为 保留 的政策文本。")
    if policy_index < 0 or policy_index >= len(docs):
        raise typer.BadParameter(f"policy-index 超出范围：0 <= index < {len(docs)}")

    selected_policy = docs[policy_index]
    console.print(
        f"[bold]Selected policy:[/bold] {selected_policy.policy_id} | "
        f"{selected_policy.title} | industry={selected_policy.industry}"
    )

    result = run_policy_analysis_poc(
        config_path=config,
        rules_path=rules,
        policy_doc=selected_policy,
    )
    _print_analysis_summary(result)


@app.command()
def demo() -> None:
    """Quick demo using default configs (same as analyze with defaults)."""
    analyze(config="configs/settings.yaml", rules="configs/rules.yaml")


@app.command("analyze-full")
def analyze_full(
    excel: str = typer.Option(..., "--excel", "-x", help="筛选结果 xlsx 文件路径"),
    policy_index: int = typer.Option(0, "--policy-index", "-i", help="有效政策列表中的 0-based 序号"),
    sheet: str = typer.Option(DEFAULT_SHEET_NAME, "--sheet", "-s", help="Excel sheet 名称"),
    keep_value: str = typer.Option("保留", "--keep-value", help="筛选结论中表示有效数据的取值"),
    config: str = typer.Option("configs/settings.yaml", "--config", "-c", help="Path to settings.yaml"),
    rules: str = typer.Option("configs/rules.yaml", "--rules", "-r", help="Path to rules.yaml"),
    freq: str = typer.Option("quarter", "--freq", help="聚合频率：quarter / month"),
    intensity_method: str = typer.Option("score_sum", "--intensity-method", help="policy_intensity 聚合方式"),
    default_period: str | None = typer.Option(None, "--default-period", help="无日期列时的默认 period，如 2024Q1"),
    current_pmi: float = typer.Option(50.0, "--current-pmi", help="当前 PMI 值"),
    use_period_effects: bool = typer.Option(False, "--use-period-effects", help="是否加入 period one-hot 效应"),
) -> None:
    """Run the full 16-step PoC pipeline with real Excel policy data.

    全流程：
    1. 从 Excel 加载保留政策，构建政策面板（真实评分）
    2. 生成模拟回归面板（行业基线 + 政策效应）
    3. 训练宏观模型
    4. 预测选定政策的宏观影响
    5. 生成模拟客户/贷款/供应链数据
    6. 供应链图谱分析 + 链主识别
    7. 客户特征工程 + 分层
    8. 授信策略生成
    9. 汇总统计 + 报告输出
    """
    from policy_poc.pipeline import run_full_pipeline

    result = run_full_pipeline(
        excel_path=excel,
        policy_index=policy_index,
        config_path=config,
        rules_path=rules,
        sheet_name=sheet,
        keep_value=keep_value,
        freq=freq,
        intensity_method=intensity_method,
        default_period=default_period,
        current_pmi=current_pmi,
        use_period_effects=use_period_effects,
    )
    _print_full_summary(result)


def _print_full_summary(result: dict) -> None:
    s = result["summary"]
    cs = s["customer_summary"]
    mp = s["macro_prediction"]
    mfs = result["macro_fit_summary"]

    console.print("\n[bold green]=== Full Pipeline Complete (Real Data) ===[/bold green]")
    console.print(f"  Policy [{result['policy_doc'].policy_id}] : {result['policy_doc'].title[:60]}...")
    console.print(f"  Industry         : {result['policy_doc'].industry}")
    console.print(f"  Policy Score     : {s['policy_score']['normalized_score']}/10")
    console.print(f"  Credit Growth    : {mp['predicted_credit_growth']}")
    console.print(f"  Predicted NPL    : {mp['predicted_npl_rate']}")
    console.print(f"  Chain Leaders    : {result['core_ids']}")
    console.print(f"  Strong Positive  : {cs['number_of_strong_positive']} customers")
    console.print(f"  Neutral          : {cs['number_of_neutral']} customers")
    console.print(f"  No Adjustment    : {cs['number_of_no_adjustment']} customers")
    console.print(f"  Total Limit Incr : {cs['total_credit_limit_increase_amount_wan']}")
    console.print(f"  Macro R²         : credit={mfs['credit_r2']}, npl={mfs['npl_r2']}")
    console.print(f"  Panel rows       : policy_panel={len(result['panel_df'])}, regression={len(result['regression_df'])}")

    output_dir = result["settings"]["paths"]["output_dir"]
    console.print(f"\n[bold]Output files:[/bold] {Path(output_dir).resolve()}/")
    console.print("  policy_score.json  macro_prediction.json  customer_features.csv")
    console.print("  credit_strategies.csv  summary.json  report.md")
    console.print(f"\n[dim]真实数据：政策文本、政策评分、行业标签 | 模拟数据：credit_growth、npl_rate、客户/贷款/供应链[/dim]")


# ---------------------------------------------------------------------------
# Commands: policy panel, simulated macro, training, prediction
# ---------------------------------------------------------------------------


@app.command("build-policy-panel")
def build_policy_panel(
    excel: str = typer.Option(..., "--excel", "-x", help="筛选结果 xlsx 文件路径"),
    out: str = typer.Option(..., "--out", help="输出 policy_panel.csv 路径"),
    config: str = typer.Option("configs/settings.yaml", "--config", "-c", help="Path to settings.yaml"),
    rules: str = typer.Option("configs/rules.yaml", "--rules", "-r", help="Path to rules.yaml"),
    freq: str = typer.Option("quarter", "--freq", help="聚合频率：quarter / month"),
    intensity_method: str = typer.Option("score_sum", "--intensity-method", help="policy_intensity 聚合方式：score_sum / score_mean / score_max"),
    default_period: str | None = typer.Option(None, "--default-period", help="无日期列时的默认 period，如 2024Q1"),
    restrict_industries: bool = typer.Option(False, "--restrict-industries", help="只保留 allowed_industries 内的行业"),
    output_dir: str | None = typer.Option(None, "--output-dir", "-o", help="输出目录，默认从 --out 推导"),
) -> None:
    """Build a policy panel CSV from a screened Excel workbook.

    流程：保留政策 → 评分 → 提取中文行业标签 → 按 period×industry 聚合。
    输出 policy_panel.csv + scored_policy_events.csv + extra_industries.csv + summary JSON。
    """
    from policy_poc.policy_panel import build_policy_panel as build_pp, save_policy_panel

    rules_dict = load_rules(rules)
    out_dir = str(Path(output_dir or Path(out).parent).resolve())

    result = build_pp(
        excel_path=excel,
        rules=rules_dict,
        output_dir=out_dir,
        freq=freq,
        intensity_method=intensity_method,
        default_period=default_period,
        restrict_industries=restrict_industries,
    )

    paths = save_policy_panel(result, out_dir, panel_filename=Path(out).name)

    summary = result["summary"]
    console.print("\n[bold green]=== Policy Panel Built ===[/bold green]")
    console.print(f"  Retained policies  : {summary['retained_policy_count']}")
    console.print(f"  Scored events      : {summary['scored_event_count']}")
    console.print(f"  Panel rows         : {len(result['panel_df'])}")
    console.print(f"  Periods            : {summary['panel_period_count']}")
    console.print(f"  Industries         : {summary['panel_industry_count']}")
    console.print(f"  Intensity range    : {summary['intensity_range']['min']:.2f} - {summary['intensity_range']['max']:.2f}")
    console.print(f"\n[bold]Output files:[/bold]")
    console.print(f"  {paths['panel_csv']}")
    console.print(f"  {paths['events_csv']}")
    console.print(f"  {paths['summary_json']}")

    # Extra industries warning
    extra = result["extra_industries_df"]
    if not extra.empty:
        console.print(f"\n[yellow][bold]Extra industries (not in allowed_industries):[/bold] {len(extra)} found[/yellow]")
        for _, row in extra.iterrows():
            console.print(f"  - {row['industry']}: {row['count']} policies")
        console.print(f"  {paths['extra_industries_csv']}")

    # Industry distribution table
    table = Table(title="行业分布（policy_panel）")
    table.add_column("Industry")
    table.add_column("Policy Count", justify="right")
    table.add_column("Intensity Sum", justify="right")
    for _, row in result["panel_df"].iterrows():
        table.add_row(str(row["industry"]), str(row["policy_count"]), f"{row['policy_intensity']:.2f}")
    console.print(table)

    console.print("\n[dim]真实数据：政策文本、政策评分、行业标签 | 行业使用中文标签，不映射为C类代码[/dim]")


@app.command("build-simulated-regression-panel")
def build_simulated_regression_panel(
    policy_panel: str = typer.Option(..., "--policy-panel", help="policy_panel.csv 路径"),
    out: str = typer.Option(..., "--out", help="输出 regression_panel.csv 路径"),
    rules: str = typer.Option("configs/rules.yaml", "--rules", "-r", help="Path to rules.yaml"),
    pmi: float | None = typer.Option(None, "--pmi", help="PMI 值，默认使用 config"),
    output_dir: str | None = typer.Option(None, "--output-dir", "-o", help="输出目录，默认从 --out 推导"),
) -> None:
    """Generate simulated regression panel from policy panel.

    基于 industry baselines + policy_intensity effect + noise 模拟 credit_growth 和 npl_rate。
    """
    from policy_poc.simulated_macro_panel import build_simulated_regression_panel as build_sim, save_simulated_regression_panel

    rules_dict = load_rules(rules)
    out_dir = str(Path(output_dir or Path(out).parent).resolve())

    result = build_sim(
        policy_panel_path=policy_panel,
        rules=rules_dict,
        output_dir=out_dir,
        pmi_value=pmi,
    )

    paths = save_simulated_regression_panel(result, out_dir, panel_filename=Path(out).name)

    s = result["summary"]
    console.print("\n[bold green]=== Simulated Regression Panel Built ===[/bold green]")
    console.print(f"  Rows               : {s['n_rows']}")
    console.print(f"  Periods            : {s['n_periods']}")
    console.print(f"  Industries         : {s['n_industries']}")
    console.print(f"  PMI                : {s['pmi_value']}")
    console.print(f"  Credit growth      : mean={s['credit_growth_stats']['mean']:.4f} [{s['credit_growth_stats']['min']:.4f}, {s['credit_growth_stats']['max']:.4f}]")
    console.print(f"  NPL rate           : mean={s['npl_rate_stats']['mean']:.4f} [{s['npl_rate_stats']['min']:.4f}, {s['npl_rate_stats']['max']:.4f}]")
    console.print(f"  Formula            : {s['simulation_formula']}")
    console.print(f"\n[bold]Output files:[/bold]")
    console.print(f"  {paths['regression_panel_csv']}")
    console.print(f"  {paths['summary_json']}")

    if s["warnings"]:
        console.print("\n[yellow][bold]Warnings:[/bold][/yellow]")
        for w in s["warnings"]:
            console.print(f"  - {w}")

    console.print(f"\n[dim]{s['data_note']}[/dim]")


@app.command("train-macro-simulated")
def train_macro_simulated(
    regression_panel: str = typer.Option(..., "--regression-panel", help="regression_panel.csv 路径"),
    model_out: str = typer.Option(..., "--model-out", help="模型输出路径 (joblib)"),
    summary_out: str = typer.Option(..., "--summary-out", help="模型摘要输出路径 (JSON)"),
    use_period_effects: bool = typer.Option(False, "--use-period-effects", help="是否加入 period one-hot 效应"),
) -> None:
    """Train MacroModel on simulated regression panel.

    使用 Chinese industry labels 的 one-hot 编码训练信贷增速和不良率模型。
    """
    import joblib
    import pandas as pd

    from policy_poc.io import save_json
    from policy_poc.macro_model import MacroModel

    df = pd.read_csv(regression_panel, encoding="utf-8-sig")

    model = MacroModel(use_period_effects=use_period_effects)
    model.fit(df)

    meta = model.fit_summary
    save_json(meta, summary_out)

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_out)

    # Also save train sample
    train_sample_path = str(Path(summary_out).parent / "train_sample.csv")
    df.head(20).to_csv(train_sample_path, index=False, encoding="utf-8-sig")

    console.print("\n[bold green]=== MacroModel Trained ===[/bold green]")
    console.print(f"  Samples            : {meta['n_samples']}")
    console.print(f"  Industries         : {meta['n_industries']}")
    console.print(f"  Period effects     : {meta['use_period_effects']} (n_periods={meta['n_periods']})")
    console.print(f"  Credit R²          : {meta['credit_r2']}")
    console.print(f"  NPL R²             : {meta['npl_r2']}")
    console.print(f"  Credit growth mean : {meta['target_means']['credit_growth']}")
    console.print(f"  NPL rate mean      : {meta['target_means']['npl_rate']}")
    console.print(f"\n[bold]Features ({len(meta['features'])}):[/bold] {', '.join(meta['features'][:8])}...")
    console.print(f"\n[bold]Output files:[/bold]")
    console.print(f"  {model_out}")
    console.print(f"  {summary_out}")
    console.print(f"  {train_sample_path}")

    # Top coefficients
    credit_coefs = sorted(meta["credit_model_coefficients"].items(), key=lambda x: -abs(x[1]))[:5]
    console.print(f"\n[bold]Top credit model coefficients:[/bold]")
    for name, coef in credit_coefs:
        console.print(f"  {name}: {coef}")

    console.print(f"\n[dim]{meta['data_note']}[/dim]")


@app.command("predict-policy-impact")
def predict_policy_impact(
    model: str = typer.Option(..., "--model", help="训练好的 macro_model.joblib 路径"),
    excel: str = typer.Option(..., "--excel", "-x", help="筛选结果 xlsx 文件路径"),
    policy_index: int = typer.Option(0, "--policy-index", "-i", help="有效政策列表中的 0-based 序号"),
    current_pmi: float = typer.Option(50.0, "--current-pmi", help="当前 PMI 值"),
    current_loan_balance: float = typer.Option(1_000_000.0, "--current-loan-balance", help="当前存量贷款余额（万元）"),
    current_npl_rate: float = typer.Option(0.018, "--current-npl-rate", help="当前不良率（小数）"),
    out: str = typer.Option(..., "--out", help="输出 JSON 路径"),
    rules: str = typer.Option("configs/rules.yaml", "--rules", "-r", help="Path to rules.yaml"),
    sheet: str = typer.Option(DEFAULT_SHEET_NAME, "--sheet", "-s", help="Excel sheet 名称"),
    keep_value: str = typer.Option("保留", "--keep-value", help="筛选结论中表示有效数据的取值"),
) -> None:
    """Predict macro impact of a single policy using a trained macro model.

    输出 JSON 包含预测的信贷增速、不良率、增量规模等。
    """
    import joblib

    from policy_poc.io import save_json
    from policy_poc.policy_scoring import score_policy

    rules_dict = load_rules(rules)
    docs = load_policy_documents_from_excel(
        excel_path=excel,
        sheet_name=sheet,
        keep_value=keep_value,
        rules=rules_dict,
    )
    if not docs:
        raise typer.BadParameter("没有找到筛选结论为 保留 的政策文本。")
    if policy_index < 0 or policy_index >= len(docs):
        raise typer.BadParameter(f"policy-index 超出范围：0 <= index < {len(docs)}")

    selected_policy = docs[policy_index]
    policy_score = score_policy(selected_policy, rules_dict)

    # Load model
    mac_model = joblib.load(model)
    if not hasattr(mac_model, "predict"):
        raise typer.BadParameter(f"模型文件 {model} 不包含 MacroModel 对象。")

    target_industries = selected_policy.industry or selected_policy.target_industries

    result = mac_model.predict(
        policy_score=policy_score.normalized_score,
        target_industries=target_industries,
        current_pmi=current_pmi,
        current_loan_balance=current_loan_balance,
        current_npl_rate=current_npl_rate,
        rules=rules_dict,
    )

    # Build output
    output_data = {
        "policy_index": policy_index,
        "policy_id": selected_policy.policy_id,
        "policy_title": selected_policy.title,
        "policy_score": policy_score.normalized_score,
        "policy_score_detail": {
            "tone_score": policy_score.tone_score,
            "tool_score": policy_score.tool_score,
            "breadth_score": policy_score.breadth_score,
            "raw_score": policy_score.raw_score,
        },
        "industry": target_industries,
        "predicted_credit_growth": result.predicted_credit_growth,
        "predicted_npl_rate": result.predicted_npl_rate,
        "incremental_loan_amount": result.incremental_loan_amount,
        "suggested_growth_target_low": result.suggested_growth_target_low,
        "suggested_growth_target_high": result.suggested_growth_target_high,
        "target_industries_used": result.target_industries_used,
        "unknown_industries": result.unknown_industries,
        "industry_forecasts": result.industry_forecasts,
        "warnings": result.warnings,
        "data_note": (
            "This prediction uses real policy text scoring but simulated "
            "credit_growth and npl_rate outcomes. 行业使用中文标签，未映射为C类代码。"
        ),
    }

    save_json(output_data, out)

    console.print("\n[bold green]=== Policy Impact Prediction ===[/bold green]")
    console.print(f"  Policy            : [{policy_index}] {selected_policy.title[:60]}...")
    console.print(f"  Industry          : {target_industries}")
    console.print(f"  Policy Score      : {policy_score.normalized_score}/10")
    console.print(f"  Predicted CG      : {result.predicted_credit_growth:.4f} ({result.predicted_credit_growth*100:.2f}%)")
    console.print(f"  Predicted NPL     : {result.predicted_npl_rate:.4f} ({result.predicted_npl_rate*100:.2f}%)")
    console.print(f"  Incremental Loan  : {result.incremental_loan_amount:.1f}万元")
    console.print(f"  Growth Target     : {result.suggested_growth_target_low:.1f} - {result.suggested_growth_target_high:.1f}万元")
    if result.warnings:
        console.print(f"\n[yellow][bold]Warnings:[/bold][/yellow]")
        for w in result.warnings:
            console.print(f"  - {w}")
    console.print(f"\n[bold]Output:[/bold] {Path(out).resolve()}")
    console.print(f"\n[dim]{output_data['data_note']}[/dim]")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _print_analysis_summary(result: dict) -> None:
    s = result["summary"]
    cs = s["customer_summary"]
    mp = s["macro_prediction"]

    console.print("\n[bold green]=== PoC Pipeline Complete ===[/bold green]")
    console.print(f"  Policy Score      : {s['policy_score']['normalized_score']}/10")
    console.print(f"  Policy Industry   : {result['policy_doc'].industry or result['policy_doc'].target_industries}")
    console.print(f"  Model Industries  : {result.get('target_industries_for_model', [])}")
    console.print(f"  Credit Growth     : {mp['predicted_credit_growth']}")
    console.print(f"  Predicted NPL     : {mp['predicted_npl_rate']}")
    console.print(f"  Strong Positive   : {cs['number_of_strong_positive']} customers")
    console.print(f"  Neutral           : {cs['number_of_neutral']} customers")
    console.print(f"  No Adjustment     : {cs['number_of_no_adjustment']} customers")
    console.print(f"  Total Limit Incr  : {cs['total_credit_limit_increase_amount_wan']}")

    output_dir = result["settings"]["paths"]["output_dir"]
    console.print(f"\n[bold]Output files:[/bold] {Path(output_dir).resolve()}/")
    console.print("  policy_score.json  macro_prediction.json  customer_features.csv")
    console.print("  credit_strategies.csv  summary.json  report.md")
    console.print("\n[dim]真实数据：政策文本、政策评分、行业标签 | 模拟数据：credit_growth、npl_rate[/dim]")


if __name__ == "__main__":
    app()
