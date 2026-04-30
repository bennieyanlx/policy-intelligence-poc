"""PoC 主流程编排模块 — 串联全部 16 个步骤端到端执行。

流程顺序：
  数据生成（Step 1-5）→ 政策评分（Step 6）→ 宏观预测（Step 7-8）
  → 图谱分析（Step 9-11）→ 客户分层（Step 12-13）
  → 策略生成（Step 14）→ 报告输出（Step 15-16）

每个步骤的输入/输出在行内注释中标注。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from rich.console import Console
from rich.panel import Panel

from policy_poc.config import load_rules, load_settings
from policy_poc.customer_segmentation import build_customer_features, segment_customers
from policy_poc.graph_model import (
    build_supply_chain_graph,
    compute_core_enterprises,
    enrich_customers_with_graph_features,
    render_graph,
)
from policy_poc.industry_resolver import parse_policy_direction
from policy_poc.io import ensure_dir
from policy_poc.macro_model import MacroModel
from policy_poc.policy_dataset import (
    DEFAULT_SHEET_NAME,
    load_policy_documents_from_excel,
    policy_documents_to_dataframe,
    save_policy_documents,
)
from policy_poc.policy_scoring import score_policy
from policy_poc.policy_panel import build_policy_panel
from policy_poc.report import build_summary, generate_markdown_report, save_outputs
from policy_poc.schemas import PolicyDocument, PolicyScore
from policy_poc.simulated_macro_panel import build_simulated_regression_panel
from policy_poc.strategy_engine import generate_credit_strategies
from policy_poc.synthetic_data import (
    create_sample_policy_document,
    generate_customers,
    generate_industry_panel_data,
    generate_loans,
    generate_supply_chain_edges,
)

console = Console()


def run_policy_analysis_poc(
    config_path: str = "configs/settings.yaml",
    rules_path: str = "configs/rules.yaml",
    policy_doc: PolicyDocument | None = None,
) -> dict[str, Any]:
    """执行完整 PoC 流程，从数据生成到报告输出。

    返回值字典包含所有中间对象，便于测试和调试：
    - policy_score: PolicyScore 对象
    - macro_prediction: MacroPredictionResult 对象
    - features_df: 客户特征 + 分层 DataFrame
    - strategies_df: 授信策略 DataFrame
    - summary: 汇总统计 dict
    - report_md: Markdown 报告字符串

    Args:
        config_path: settings.yaml 路径
        rules_path: rules.yaml 路径

    Returns:
        包含所有输出对象的字典（见上方字段说明）
    """
    # ---- Load configuration ----
    settings = load_settings(config_path)
    rules = load_rules(rules_path)
    random_seed = settings["runtime"]["random_seed"]
    output_dir = settings["paths"]["output_dir"]

    ensure_dir(output_dir)

    console.print(Panel.fit("[bold blue]Policy Intelligence PoC Pipeline[/bold blue]", border_style="blue"))
    console.print(f"random_seed={random_seed}, output_dir={output_dir}\n")

    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    #  Step 1-5: 模拟数据生成
    #  输入：无（从零生成）  |  输出：policy_doc, panel_df, customers_df, loans_df, edges_df
    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    console.print("[bold]Step 1-5:[/bold] Generating synthetic data ...")

    if policy_doc is None:
        policy_doc = create_sample_policy_document()

    panel_df = generate_industry_panel_data(random_seed)
    customers_df = generate_customers(random_seed)
    loans_df = generate_loans(customers_df, random_seed)
    edges_df = generate_supply_chain_edges(customers_df, random_seed)

    target_industries_for_model = _resolve_pipeline_target_industries(policy_doc, panel_df, rules)

    console.print(
        f"  policy={policy_doc.policy_id}, "
        f"industry={policy_doc.industry or policy_doc.target_industries}, "
        f"model_industries={target_industries_for_model}, "
        f"panel={len(panel_df)} rows, "
        f"customers={len(customers_df)}, "
        f"loans={len(loans_df)}, "
        f"edges={len(edges_df)}"
    )
    console.print(f"  [dim]data_note: credit_growth 和 npl_rate 为模拟数据，非真实观测结果[/dim]")

    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    #  Step 6: 政策评分（关键词 + 正则）
    #  输入：policy_doc  |  输出：policy_score (tone/tool/breadth/normalized)
    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    console.print("[bold]Step 6:[/bold] Scoring policy ...")

    policy_score = score_policy(policy_doc, rules)
    console.print(
        f"  tone={policy_score.tone_score}, "
        f"tool={policy_score.tool_score}, "
        f"breadth={policy_score.breadth_score}, "
        f"raw={policy_score.raw_score}, "
        f"normalized={policy_score.normalized_score}/10"
    )

    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    #  Step 7-8: 宏观模型训练 + 预测
    #  输入：panel_df, policy_score  |  输出：macro_prediction (信贷增速/不良率/增量规模)
    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    console.print("[bold]Step 7-8:[/bold] Training macro model + predicting ...")

    model = MacroModel()
    model.fit(panel_df)

    # 存量贷款总余额，用于缩放增量信贷规模
    current_loan_balance = loans_df["loan_balance"].sum()

    macro_prediction = model.predict(
        policy_score=policy_score.normalized_score,
        target_industries=target_industries_for_model,
        current_pmi=50.0,  # PMI 中性值作为 PoC 默认假设
        current_loan_balance=current_loan_balance,
        current_npl_rate=rules["macro_prediction"]["current_npl_rate"],
        rules=rules,
    )
    # Save model fit summary
    macro_fit_summary = model.fit_summary
    console.print(
        f"  credit_growth={macro_prediction.predicted_credit_growth:.4f} "
        f"({macro_prediction.predicted_credit_growth*100:.2f}%), "
        f"npl_rate={macro_prediction.predicted_npl_rate:.4f} "
        f"({macro_prediction.predicted_npl_rate*100:.2f}%)"
    )
    console.print(f"  credit_r2={macro_fit_summary['credit_r2']}, npl_r2={macro_fit_summary['npl_r2']}")

    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    #  Step 9-11: 供应链图谱构建 + 链主识别 + 特征合并
    #  输入：customers_df, edges_df  |  输出：customers_df（新增 is_core 列）
    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    console.print("[bold]Step 9-11:[/bold] Building supply-chain graph + identifying chain leaders ...")

    graph = build_supply_chain_graph(customers_df, edges_df)
    core_ids = compute_core_enterprises(graph, top_n=2)
    customers_df = enrich_customers_with_graph_features(customers_df, core_ids)

    core_names = customers_df[customers_df["customer_id"].isin(core_ids)]["customer_name"].tolist()
    console.print(f"  chain_leaders: {core_names}")

    # Render graph image
    graph_img_path = f"{output_dir}/supply_chain_graph.png"
    render_graph(graph, core_ids, graph_img_path, title=f"供应链产业链图谱 — {policy_doc.title[:30]}...")
    console.print(f"  graph_image: {graph_img_path}")

    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    #  Step 12-13: 客户特征工程 + 分层
    #  输入：customers_df (含 is_core), loans_df, policy_score  |  输出：features_df (含 segment)
    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    console.print("[bold]Step 12-13:[/bold] Building customer features + segmenting ...")

    features_df = build_customer_features(
        customers_df, loans_df, policy_score, target_industries_for_model, rules
    )
    features_df = segment_customers(features_df, rules)

    seg_counts = features_df["segment"].value_counts().to_dict()
    console.print(
        f"  strong_positive={seg_counts.get('strong_positive', 0)}, "
        f"neutral={seg_counts.get('neutral', 0)}, "
        f"no_adjustment={seg_counts.get('no_adjustment', 0)}"
    )

    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    #  Step 14: 授信策略生成
    #  输入：features_df (含 segment), loans_df  |  输出：strategies_df (逐户策略)
    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    console.print("[bold]Step 14:[/bold] Generating credit strategies ...")

    strategies_df = generate_credit_strategies(features_df, loans_df, rules)

    total_increase = strategies_df["credit_limit_increase_amount"].sum()
    console.print(f"  total_credit_limit_increase={total_increase:.1f}万元")

    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    #  Step 15-16: 汇总统计 + 报告生成 + 文件保存
    #  输入：policy_score, macro_prediction, features_df, strategies_df
    #  输出：data/processed/outputs/ 下的 6 个文件
    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    console.print("[bold]Step 15-16:[/bold] Building report + saving outputs ...")

    summary = build_summary(policy_score, macro_prediction, features_df, strategies_df)
    summary["policy_title"] = policy_doc.title
    summary["policy_industry"] = policy_doc.industry
    summary["model_target_industries"] = target_industries_for_model
    summary["source_url"] = policy_doc.source_url
    report_md = generate_markdown_report(policy_score, macro_prediction, features_df, strategies_df, summary)
    save_outputs(policy_score, macro_prediction, features_df, strategies_df, summary, report_md, output_dir)

    console.print(f"\n[green]All outputs saved to {output_dir}/[/green]")

    # Return result dict for programmatic use (e.g., tests)
    return {
        "settings": settings,
        "rules": rules,
        "policy_doc": policy_doc,
        "target_industries_for_model": target_industries_for_model,
        "policy_score": policy_score,
        "macro_prediction": macro_prediction,
        "macro_fit_summary": macro_fit_summary,
        "panel_df": panel_df,
        "customers_df": customers_df,
        "loans_df": loans_df,
        "edges_df": edges_df,
        "graph": graph,
        "core_ids": core_ids,
        "features_df": features_df,
        "strategies_df": strategies_df,
        "summary": summary,
        "report_md": report_md,
    }



def run_policy_dataset_scoring(
    excel_path: str,
    config_path: str = "configs/settings.yaml",
    rules_path: str = "configs/rules.yaml",
    sheet_name: str = DEFAULT_SHEET_NAME,
    keep_value: str = "保留",
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Load the screened Excel workbook, keep only valid policies, and score all of them."""
    settings = load_settings(config_path)
    rules = load_rules(rules_path)
    resolved_output_dir = output_dir or settings["paths"]["output_dir"]
    ensure_dir(resolved_output_dir)

    docs = load_policy_documents_from_excel(
        excel_path=excel_path,
        sheet_name=sheet_name,
        keep_value=keep_value,
        rules=rules,
    )

    dataset_paths = save_policy_documents(docs, resolved_output_dir)
    score_rows: list[dict[str, Any]] = []
    detailed_scores: list[dict[str, Any]] = []

    for doc in docs:
        score = score_policy(doc, rules)
        score_rows.append(_score_row(doc, score))
        detailed_scores.append({"policy": doc.model_dump(), "score": score.model_dump()})

    scores_df = pd.DataFrame(score_rows)
    scores_csv_path = f"{resolved_output_dir}/policy_scores.csv"
    scores_jsonl_path = f"{resolved_output_dir}/policy_scores.jsonl"
    detailed_json_path = f"{resolved_output_dir}/policy_scores_detailed.json"

    scores_df.to_csv(scores_csv_path, index=False, encoding="utf-8-sig")
    with open(scores_jsonl_path, "w", encoding="utf-8") as f:
        for item in detailed_scores:
            import json

            f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")

    from policy_poc.io import save_json

    save_json(detailed_scores, detailed_json_path)

    return {
        "docs": docs,
        "scores_df": scores_df,
        "dataset_paths": dataset_paths,
        "scores_csv_path": scores_csv_path,
        "scores_jsonl_path": scores_jsonl_path,
        "detailed_json_path": detailed_json_path,
        "output_dir": resolved_output_dir,
        "summary": {
            "valid_policy_count": len(docs),
            "average_score": round(float(scores_df["normalized_score"].mean()), 3) if not scores_df.empty else 0.0,
            "industry_counts": _count_policy_industries(docs),
        },
    }


def run_full_pipeline(
    excel_path: str,
    policy_index: int = 0,
    config_path: str = "configs/settings.yaml",
    rules_path: str = "configs/rules.yaml",
    sheet_name: str = DEFAULT_SHEET_NAME,
    keep_value: str = "保留",
    freq: str = "quarter",
    intensity_method: str = "score_sum",
    default_period: str | None = None,
    current_pmi: float = 50.0,
    use_period_effects: bool = False,
) -> dict[str, Any]:
    """Execute the full 16-step PoC pipeline with real policy data.

    Data flow:
      Real Excel (筛选结论 == 保留)
        → Step A: Build policy panel (real scoring)
        → Step B: Build simulated regression panel
        → Step C: Train MacroModel
        → Step D: Predict for selected policy
        → Step 1-5: Generate synthetic customers/loans/supply-chain
        → Step 6: Score selected policy
        → Step 9-11: Supply-chain graph + chain leader identification
        → Step 12-13: Customer feature engineering + segmentation
        → Step 14: Credit strategy generation
        → Step 15-16: Summary + report + save outputs

    Returns:
        Dict with all intermediate objects and output file paths.
    """
    import tempfile

    settings = load_settings(config_path)
    rules = load_rules(rules_path)
    random_seed = settings["runtime"]["random_seed"]
    output_dir = settings["paths"]["output_dir"]

    ensure_dir(output_dir)

    console.print(Panel.fit("[bold blue]Policy Intelligence PoC — Full Pipeline (Real Data)[/bold blue]", border_style="blue"))
    console.print(f"excel={excel_path}, output_dir={output_dir}\n")

    # ── Load selected policy from Excel ──────────────────────────────────
    docs = load_policy_documents_from_excel(
        excel_path=excel_path, sheet_name=sheet_name, keep_value=keep_value, rules=rules,
    )
    if not docs:
        raise ValueError("没有找到筛选结论为 保留 的政策文本。")
    if policy_index < 0 or policy_index >= len(docs):
        raise ValueError(f"policy-index 超出范围：0 <= index < {len(docs)}")

    selected_policy = docs[policy_index]
    console.print(
        f"[bold]Selected policy:[/bold] [{policy_index}] {selected_policy.policy_id} | "
        f"{selected_policy.title[:60]}... | industry={selected_policy.industry}"
    )

    # ── Step A: Build policy panel from ALL retained policies ────────────
    console.print("\n[bold]Step A:[/bold] Building policy panel from real Excel ...")
    with tempfile.TemporaryDirectory() as tmpdir:
        panel_result = build_policy_panel(
            excel_path=excel_path,
            rules=rules,
            output_dir=tmpdir,
            freq=freq,
            intensity_method=intensity_method,
            default_period=default_period,
        )
        panel_df = panel_result["panel_df"]
        console.print(
            f"  panel={len(panel_df)} rows, "
            f"periods={panel_result['summary']['panel_period_count']}, "
            f"industries={panel_result['summary']['panel_industry_count']}"
        )

        # ── Step B: Build simulated regression panel ─────────────────────
        console.print("[bold]Step B:[/bold] Generating simulated regression panel ...")
        panel_csv = f"{tmpdir}/policy_panel.csv"
        panel_df.to_csv(panel_csv, index=False, encoding="utf-8-sig")
        sim_result = build_simulated_regression_panel(
            policy_panel_path=panel_csv,
            rules=rules,
            output_dir=tmpdir,
            pmi_value=current_pmi,
        )
        regression_df = sim_result["regression_df"]
        console.print(
            f"  regression_panel={len(regression_df)} rows, "
            f"cg_mean={regression_df['credit_growth'].mean():.4f}, "
            f"npl_mean={regression_df['npl_rate'].mean():.4f}"
        )

    # ── Step C: Train MacroModel ─────────────────────────────────────────
    console.print("[bold]Step C:[/bold] Training MacroModel on regression panel ...")
    model = MacroModel(use_period_effects=use_period_effects)
    model.fit(regression_df)
    macro_fit_summary = model.fit_summary
    console.print(
        f"  n_samples={macro_fit_summary['n_samples']}, "
        f"n_industries={macro_fit_summary['n_industries']}, "
        f"credit_r2={macro_fit_summary['credit_r2']}, "
        f"npl_r2={macro_fit_summary['npl_r2']}"
    )

    # ── Step 1-5: Generate synthetic customers/loans/edges ───────────────
    console.print("\n[bold]Step 1-5:[/bold] Generating synthetic customer/loan/supply-chain data ...")
    customers_df = generate_customers(random_seed)
    loans_df = generate_loans(customers_df, random_seed)
    edges_df = generate_supply_chain_edges(customers_df, random_seed)

    target_industries_for_model = selected_policy.industry or selected_policy.target_industries
    console.print(
        f"  customers={len(customers_df)}, loans={len(loans_df)}, edges={len(edges_df)}, "
        f"target_industries={target_industries_for_model}"
    )

    # ── Step 6: Score selected policy ────────────────────────────────────
    console.print("[bold]Step 6:[/bold] Scoring selected policy ...")
    policy_score = score_policy(selected_policy, rules)
    console.print(
        f"  tone={policy_score.tone_score}, tool={policy_score.tool_score}, "
        f"breadth={policy_score.breadth_score}, normalized={policy_score.normalized_score}/10"
    )

    # ── Step 7-8: Predict macro impact ───────────────────────────────────
    console.print("[bold]Step 7-8:[/bold] Predicting macro impact ...")
    current_loan_balance = loans_df["loan_balance"].sum()
    macro_prediction = model.predict(
        policy_score=policy_score.normalized_score,
        target_industries=target_industries_for_model,
        current_pmi=current_pmi,
        current_loan_balance=current_loan_balance,
        current_npl_rate=rules["macro_prediction"]["current_npl_rate"],
        rules=rules,
    )
    console.print(
        f"  credit_growth={macro_prediction.predicted_credit_growth:.4f} "
        f"({macro_prediction.predicted_credit_growth*100:.2f}%), "
        f"npl_rate={macro_prediction.predicted_npl_rate:.4f} "
        f"({macro_prediction.predicted_npl_rate*100:.2f}%)"
    )

    # ── Step 9-11: Supply-chain graph + chain leaders ────────────────────
    console.print("[bold]Step 9-11:[/bold] Building supply-chain graph + identifying chain leaders ...")
    graph = build_supply_chain_graph(customers_df, edges_df)
    core_ids = compute_core_enterprises(graph, top_n=2)
    customers_df = enrich_customers_with_graph_features(customers_df, core_ids)
    core_names = customers_df[customers_df["customer_id"].isin(core_ids)]["customer_name"].tolist()
    console.print(f"  chain_leaders: {core_names}")

    # Render graph image
    graph_img_path = f"{output_dir}/supply_chain_graph.png"
    render_graph(graph, core_ids, graph_img_path, title=f"供应链产业链图谱 — {selected_policy.title[:30]}...")
    console.print(f"  graph_image: {graph_img_path}")

    # ── Step 12-13: Customer features + segmentation ─────────────────────
    console.print("[bold]Step 12-13:[/bold] Building customer features + segmenting ...")
    features_df = build_customer_features(
        customers_df, loans_df, policy_score, target_industries_for_model, rules
    )
    features_df = segment_customers(features_df, rules)
    seg_counts = features_df["segment"].value_counts().to_dict()
    console.print(
        f"  strong_positive={seg_counts.get('strong_positive', 0)}, "
        f"neutral={seg_counts.get('neutral', 0)}, "
        f"no_adjustment={seg_counts.get('no_adjustment', 0)}"
    )

    # ── Step 14: Credit strategies ───────────────────────────────────────
    console.print("[bold]Step 14:[/bold] Generating credit strategies ...")
    strategies_df = generate_credit_strategies(features_df, loans_df, rules)
    total_increase = strategies_df["credit_limit_increase_amount"].sum()
    console.print(f"  total_credit_limit_increase={total_increase:.1f}万元")

    # ── Step 15-16: Summary + report + save ──────────────────────────────
    console.print("[bold]Step 15-16:[/bold] Building report + saving outputs ...")
    summary = build_summary(policy_score, macro_prediction, features_df, strategies_df)
    summary["policy_title"] = selected_policy.title
    summary["policy_industry"] = selected_policy.industry
    summary["model_target_industries"] = target_industries_for_model
    summary["source_url"] = selected_policy.source_url
    summary["macro_fit_summary"] = {
        "n_samples": macro_fit_summary["n_samples"],
        "n_industries": macro_fit_summary["n_industries"],
        "credit_r2": macro_fit_summary["credit_r2"],
        "npl_r2": macro_fit_summary["npl_r2"],
        "data_note": macro_fit_summary["data_note"],
    }
    report_md = generate_markdown_report(policy_score, macro_prediction, features_df, strategies_df, summary)
    save_outputs(policy_score, macro_prediction, features_df, strategies_df, summary, report_md, output_dir)

    console.print(f"\n[green]All outputs saved to {output_dir}/[/green]")

    return {
        "settings": settings,
        "rules": rules,
        "policy_doc": selected_policy,
        "target_industries_for_model": target_industries_for_model,
        "policy_score": policy_score,
        "macro_prediction": macro_prediction,
        "macro_fit_summary": macro_fit_summary,
        "panel_df": panel_df,
        "regression_df": regression_df,
        "customers_df": customers_df,
        "loans_df": loans_df,
        "edges_df": edges_df,
        "graph": graph,
        "core_ids": core_ids,
        "features_df": features_df,
        "strategies_df": strategies_df,
        "summary": summary,
        "report_md": report_md,
    }


# ══════════════════════════════════════════════════════════════════════
# Original functions below (kept for backward compatibility)
# ══════════════════════════════════════════════════════════════════════


def _resolve_pipeline_target_industries(
    policy_doc: PolicyDocument,
    panel_df: pd.DataFrame,
    rules: dict[str, Any],
) -> list[str]:
    """Resolve target industries using Chinese labels from policy document.

    Uses doc.industry (Chinese labels) directly. Falls back to known industries
    from panel_df if no match found.
    """
    known_industries = set(panel_df["industry"].astype(str).unique())

    # Try doc.industry first (Chinese labels from 政策方向)
    if policy_doc.industry:
        resolved = [ind for ind in policy_doc.industry if ind in known_industries]
        if resolved:
            return resolved

    # Try target_industries (legacy alias)
    if policy_doc.target_industries:
        resolved = [ind for ind in policy_doc.target_industries if ind in known_industries]
        if resolved:
            return resolved

    # Fallback
    fallback = rules.get("macro_prediction", {}).get("fallback_industries", [])
    fallback = [ind for ind in fallback if ind in known_industries]
    return fallback or sorted(known_industries)
    known_industries = set(panel_df["industry"].astype(str).unique())

    # Try doc.industry first (Chinese labels from 政策方向)
    if policy_doc.industry:
        resolved = [ind for ind in policy_doc.industry if ind in known_industries]
        if resolved:
            return resolved

    # Try target_industries (legacy alias)
    if policy_doc.target_industries:
        resolved = [ind for ind in policy_doc.target_industries if ind in known_industries]
        if resolved:
            return resolved

    # Fallback
    fallback = rules.get("macro_prediction", {}).get("fallback_industries", [])
    fallback = [ind for ind in fallback if ind in known_industries]
    return fallback or sorted(known_industries)


def _score_row(doc: PolicyDocument, score: PolicyScore) -> dict[str, Any]:
    return {
        "policy_id": doc.policy_id,
        "title": doc.title,
        "effective_date": doc.effective_date,
        "industry": "、".join(doc.industry),
        "target_industries": "、".join(doc.target_industries),
        "source_url": doc.source_url,
        "screening_decision": doc.metadata.get("screening_decision", ""),
        "relatedness": doc.metadata.get("relatedness", ""),
        "tone_score": score.tone_score,
        "tool_score": score.tool_score,
        "breadth_score": score.breadth_score,
        "raw_score": score.raw_score,
        "normalized_score": score.normalized_score,
        "matched_tools": "；".join(score.matched_tools),
        "matched_industries": "、".join(score.matched_industries),
        "tool_evidence_count": len([x for x in score.matched_tool_details if x.get("type") != "__aggregate__"]),
        "tone_evidence_count": len(score.matched_tone_signals),
        "industry_evidence_count": len(score.matched_industry_details),
    }


def _count_policy_industries(docs: list[PolicyDocument]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for doc in docs:
        for industry in doc.industry:
            counts[industry] = counts.get(industry, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
