"""报告生成模块 — 汇总统计、JSON 输出和 Markdown 报告。

输出文件用途：
- policy_score.json / macro_prediction.json : 结构化机器可读结果
- customer_features.csv / credit_strategies.csv : 供 Excel 查看的明细表
- summary.json : 关键统计指标汇总
- report.md : 面向业务人员的可读报告

注意：所有金额字段单位为万元，百分比在报告中格式化展示。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from policy_poc.io import ensure_dir, save_dataframe, save_json
from policy_poc.schemas import MacroPredictionResult, PolicyScore


def build_summary(
    policy_score: PolicyScore,
    macro_prediction: MacroPredictionResult,
    features_df: pd.DataFrame,
    strategies_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build a high-level summary dict from all pipeline outputs.

    Returns:
        Dict suitable for JSON serialization and Markdown rendering.
    """
    segment_counts = features_df["segment"].value_counts().to_dict()

    return {
        "policy_title": "四川省促进高端能源装备重点产业链建圈强链的若干政策措施",
        "policy_id": policy_score.policy_id,
        "policy_score": {
            "tone_score": policy_score.tone_score,
            "tool_score": policy_score.tool_score,
            "breadth_score": policy_score.breadth_score,
            "raw_score": policy_score.raw_score,
            "normalized_score": policy_score.normalized_score,
            "matched_tools": policy_score.matched_tools,
        },
        "macro_prediction": {
            "predicted_credit_growth": f"{macro_prediction.predicted_credit_growth * 100:.2f}%",
            "predicted_npl_rate": f"{macro_prediction.predicted_npl_rate * 100:.4f}%",
            "incremental_loan_amount_wan": f"{macro_prediction.incremental_loan_amount:.1f}万元",
            "suggested_growth_target_low_wan": f"{macro_prediction.suggested_growth_target_low:.1f}万元",
            "suggested_growth_target_high_wan": f"{macro_prediction.suggested_growth_target_high:.1f}万元",
        },
        "customer_summary": {
            "number_of_existing_customers": len(features_df),
            "number_of_strong_positive": segment_counts.get("strong_positive", 0),
            "number_of_neutral": segment_counts.get("neutral", 0),
            "number_of_no_adjustment": segment_counts.get("no_adjustment", 0),
            "total_credit_limit_increase_amount_wan": f"{strategies_df['credit_limit_increase_amount'].sum():.1f}万元",
        },
    }


def generate_markdown_report(
    policy_score: PolicyScore,
    macro_prediction: MacroPredictionResult,
    features_df: pd.DataFrame,
    strategies_df: pd.DataFrame,
    summary: dict[str, Any],
) -> str:
    """生成面向业务人员的 Markdown 报告。

    包含六部分：政策评分 → 宏观预测 → 客户分层 → 强利好客户列表 → 策略概览 → 重要说明。
    金额统一以万元显示；百分比以 xx.xx% 格式展示；BP 直接展示为数字。

    Returns:
        Markdown 字符串。
    """
    # 仅强利好客户需单独展示明细表；中性/暂不调整仅统计不列明细
    sp_customers = strategies_df[strategies_df["segment"] == "strong_positive"]

    lines: list[str] = []

    lines.append("# 政策智能分析与银行信贷策略生成 PoC 报告")
    lines.append("")
    lines.append("> **重要声明**：本报告基于模拟数据生成，仅用于 PoC 验证，不构成真实授信建议。")
    lines.append("")

    # --- 1. 政策评分 ---
    lines.append("## 一、政策评分结果")
    lines.append("")
    lines.append(f"- **政策名称**：{summary['policy_title']}")
    lines.append(f"- **政策编号**：{summary['policy_id']}")
    lines.append(f"- **基调分 (tone_score)**：{policy_score.tone_score}")
    lines.append(f"- **工具分 (tool_score)**：{policy_score.tool_score}")
    lines.append(f"- **广度分 (breadth_score)**：{policy_score.breadth_score}")
    lines.append(f"- **原始分 (raw_score)**：{policy_score.raw_score}")
    lines.append(f"- **归一化分 (normalized_score)**：{policy_score.normalized_score} / 10")
    lines.append(f"- **匹配工具**：{', '.join(policy_score.matched_tools) if policy_score.matched_tools else '无'}")

    # --- 2. 宏观预测 ---
    lines.append("")
    lines.append("## 二、宏观预测结果")
    lines.append("")
    lines.append(f"- **预测行业信贷增速**：{macro_prediction.predicted_credit_growth * 100:.2f}%")
    lines.append(f"- **预测行业不良率**：{macro_prediction.predicted_npl_rate * 100:.4f}%")
    lines.append(f"- **增量信贷规模**：{macro_prediction.incremental_loan_amount:.1f} 万元")
    lines.append(f"- **建议增长目标（保守）**：{macro_prediction.suggested_growth_target_low:.1f} 万元")
    lines.append(f"- **建议增长目标（积极）**：{macro_prediction.suggested_growth_target_high:.1f} 万元")

    # --- 3. 客户分层统计 ---
    lines.append("")
    lines.append("## 三、客户分层统计")
    lines.append("")
    cs = summary["customer_summary"]
    lines.append(f"- **存量客户总数**：{cs['number_of_existing_customers']}")
    lines.append(f"- **强利好 (strong_positive)**：{cs['number_of_strong_positive']} 户")
    lines.append(f"- **中性 (neutral)**：{cs['number_of_neutral']} 户")
    lines.append(f"- **暂不调整 (no_adjustment)**：{cs['number_of_no_adjustment']} 户")
    lines.append(f"- **合计拟增授信额度**：{cs['total_credit_limit_increase_amount_wan']}")

    # --- 4. 强利好客户列表 ---
    lines.append("")
    lines.append("## 四、强利好客户列表")
    lines.append("")
    if not sp_customers.empty:
        lines.append("| 客户名称 | 政策匹配分 | 链主 | 当前额度(万元) | 增额(万元) | 降息(BP) |")
        lines.append("|----------|-----------|------|---------------|-----------|---------|")
        for _, r in sp_customers.iterrows():
            lines.append(
                f"| {r['customer_name']} "
                f"| {r['policy_match_score']} "
                f"| {'是' if r['is_core'] else '否'} "
                f"| {r['current_credit_limit']:.1f} "
                f"| {r['credit_limit_increase_amount']:.1f} "
                f"| {int(r['rate_cut_bp'])}BP |"
            )
    else:
        lines.append("无强利好客户。")

    # --- 5. 授信策略样例 ---
    lines.append("")
    lines.append("## 五、授信策略概览")
    lines.append("")
    lines.append("| 分段 | 客户数 | 策略动作 | 降息幅度 | 额度调整 |")
    lines.append("|------|-------|---------|---------|---------|")
    lines.append(f"| 强利好 | {cs['number_of_strong_positive']} | 降息+增额 | 15-20BP | +15% |")
    lines.append(f"| 中性 | {cs['number_of_neutral']} | 维持+观察 | 0BP | 0% |")
    lines.append(f"| 暂不调整 | {cs['number_of_no_adjustment']} | 贷后监控 | 0BP | 0% |")

    # --- 6. 重要说明 ---
    lines.append("")
    lines.append("## 六、重要说明")
    lines.append("")
    lines.append("1. 本报告所有数据均为程序自动生成的模拟数据，仅用于验证 PoC 流程可行性。")
    lines.append("2. 政策评分基于规则引擎（关键词匹配 + 正则解析），不涉及 NLP 模型。")
    lines.append("3. 宏观预测使用简化的线性回归模型（行业 one-hot + policy_intensity + PMI），")
    lines.append("   并非严格的计量经济学面板回归。")
    lines.append("4. 产业链图谱为模拟网络（东方电气、成发科技设计为高连接度节点）。")
    lines.append("5. 客户分层和策略生成基于阈值规则，未引入复杂优化模型。")
    lines.append("6. **本结果不可直接用于真实授信决策。**")
    lines.append("")
    lines.append("---")
    lines.append(f"生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

    return "\n".join(lines)


def save_outputs(
    policy_score: PolicyScore,
    macro_prediction: MacroPredictionResult,
    features_df: pd.DataFrame,
    strategies_df: pd.DataFrame,
    summary: dict[str, Any],
    report_md: str,
    output_dir: str,
) -> None:
    """将所有输出持久化到 output_dir。

    生成 6 个文件：
    - policy_score.json      政策评分（结构化）
    - macro_prediction.json  宏观预测（结构化）
    - customer_features.csv  客户特征及分层明细
    - credit_strategies.csv  逐户授信策略明细
    - summary.json           汇总统计（供下游系统读取）
    - report.md              业务可读报告
    """
    out = ensure_dir(output_dir)

    save_json(policy_score.model_dump(), out / "policy_score.json")
    save_json(macro_prediction.model_dump(), out / "macro_prediction.json")
    save_dataframe(features_df, out / "customer_features.csv")
    save_dataframe(strategies_df, out / "credit_strategies.csv")
    save_json(summary, out / "summary.json")

    (out / "report.md").write_text(report_md, encoding="utf-8")
