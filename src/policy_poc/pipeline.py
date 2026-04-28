"""PoC 主流程编排模块 — 串联全部 16 个步骤端到端执行。

流程顺序：
  数据生成（Step 1-5）→ 政策评分（Step 6）→ 宏观预测（Step 7-8）
  → 图谱分析（Step 9-11）→ 客户分层（Step 12-13）
  → 策略生成（Step 14）→ 报告输出（Step 15-16）

每个步骤的输入/输出在行内注释中标注。
"""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.panel import Panel

from policy_poc.config import load_rules, load_settings
from policy_poc.customer_segmentation import build_customer_features, segment_customers
from policy_poc.graph_model import (
    build_supply_chain_graph,
    compute_core_enterprises,
    enrich_customers_with_graph_features,
)
from policy_poc.io import ensure_dir
from policy_poc.macro_model import MacroModel
from policy_poc.policy_scoring import score_policy
from policy_poc.report import build_summary, generate_markdown_report, save_outputs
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

    policy_doc = create_sample_policy_document()
    panel_df = generate_industry_panel_data(random_seed)
    customers_df = generate_customers(random_seed)
    loans_df = generate_loans(customers_df, random_seed)
    edges_df = generate_supply_chain_edges(customers_df, random_seed)

    console.print(
        f"  policy={policy_doc.policy_id}, "
        f"panel={len(panel_df)} rows, "
        f"customers={len(customers_df)}, "
        f"loans={len(loans_df)}, "
        f"edges={len(edges_df)}"
    )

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
        target_industries=policy_doc.target_industries,
        current_pmi=50.0,  # PMI 中性值作为 PoC 默认假设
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

    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    #  Step 12-13: 客户特征工程 + 分层
    #  输入：customers_df (含 is_core), loans_df, policy_score  |  输出：features_df (含 segment)
    # ≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡≡
    console.print("[bold]Step 12-13:[/bold] Building customer features + segmenting ...")

    features_df = build_customer_features(
        customers_df, loans_df, policy_score, policy_doc.target_industries, rules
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
    report_md = generate_markdown_report(policy_score, macro_prediction, features_df, strategies_df, summary)
    save_outputs(policy_score, macro_prediction, features_df, strategies_df, summary, report_md, output_dir)

    console.print(f"\n[green]All outputs saved to {output_dir}/[/green]")

    # Return result dict for programmatic use (e.g., tests)
    return {
        "settings": settings,
        "rules": rules,
        "policy_doc": policy_doc,
        "policy_score": policy_score,
        "macro_prediction": macro_prediction,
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
