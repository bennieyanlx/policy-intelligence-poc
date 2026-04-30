# policy-intelligence-poc

Policy Intelligence Analysis & Bank Credit Strategy Generation — Proof of Concept.

## 项目简介

验证"政策智能分析与银行信贷策略生成"端到端流程的可行性。
当前阶段所有数据均使用程序自动生成的模拟数据，不接入真实数据源。

## PoC 业务流程

```
政策文本输入 → 政策规则化解析与力度评分 → 宏观预测(行业信贷增速/风险)
  → 产业链图谱分析(链主识别) → 客户特征工程 → 客户分层
    → 授信策略生成 → PoC 结果报告
```

## 项目结构

```
policy-intelligence-poc/
├── configs/
│   ├── settings.yaml          # 项目配置 (路径、随机种子、日志)
│   └── rules.yaml             # 业务规则 (评分权重、阈值、策略参数)
├── data/
│   ├── raw/                   # 原始政策文本
│   ├── processed/outputs/     # PoC 输出文件
│   └── samples/               # 示例数据
├── src/policy_poc/
│   ├── cli.py                 # Typer CLI (analyze / demo 命令)
│   ├── config.py              # 配置加载
│   ├── schemas.py             # Pydantic 数据模型
│   ├── io.py                  # 文件读写工具
│   ├── synthetic_data.py      # 模拟数据生成
│   ├── pipeline.py            # 主流程编排
│   ├── policy_scoring.py      # 政策规则化评分
│   ├── macro_model.py         # 宏观预测 (线性回归)
│   ├── graph_model.py         # 产业链图谱分析 (networkx)
│   ├── customer_segmentation.py # 客户特征工程 + 分层
│   ├── strategy_engine.py     # 授信策略生成
│   └── report.py              # 报告生成 (JSON + Markdown)
└── tests/
    ├── test_smoke.py          # 导入和配置加载测试
    └── test_pipeline.py       # 全流程集成测试
```

## 安装

```bash
# 创建虚拟环境 (需要 Python >= 3.9)
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 安装项目及依赖
pip install -e ".[dev]"
```

## 运行

```bash
# 方式一：快速演示 (使用默认配置)
policy-poc demo

# 方式二：完整命令
policy-poc analyze

# 方式三：自定义配置
policy-poc analyze --config configs/settings.yaml --rules configs/rules.yaml

# 方式四：作为 Python 模块运行
python -m policy_poc.cli demo
```

## 输出文件

运行后，输出文件位于 `data/processed/outputs/`：

| 文件 | 说明 |
|------|------|
| `policy_score.json` | 政策评分详情 (tone/tool/breadth/normalized) |
| `macro_prediction.json` | 宏观预测 (信贷增速/不良率/增量规模) |
| `customer_features.csv` | 客户特征与分层结果 |
| `credit_strategies.csv` | 逐户授信策略 |
| `summary.json` | 汇总统计 |
| `report.md` | Markdown 业务报告 |

## 运行测试

```bash
pytest
```

## 当前限制

- 所有数据为模拟生成，不反映真实经济情况
- 政策评分为简单规则引擎 (关键词 + 正则)，不使用 NLP 模型
- 宏观模型为简化线性回归 (industry one-hot)，非严格计量经济学面板回归
- 产业链图谱为模拟网络 (东方电气、成发科技设计为高连接度节点)
- 客户分层基于阈值规则，未引入复杂优化
- **不可直接用于真实授信决策**

## 后续演进方向

1. 接入真实政策库 (政府网站爬取 / 数据库同步)
2. 接入银行真实客户和贷款数据
3. 将宏观模型替换为正式面板回归或时间序列模型
4. 引入 NLP 模型增强政策解析 (打标、实体识别、关系抽取)
5. 增强产业链图谱 (接入工商数据、供应链票据数据)
6. 增加授信策略模拟和回测
7. 增加 Web API 或前端看板

## 接入已筛选政策 Excel

如果已经有筛选结果表，默认读取 `截图筛选结果_含原文` sheet：

- `筛选结论 == 保留` 的行会作为有效政策数据
- `原文全文_截断` 会作为政策文本输入评分引擎
- `政策方向` 会被拆分为 `industry` 标签，自动剔除 `其他`
- `industry` 标签会按 `configs/rules.yaml` 中的 `industry_mapping.direction_to_codes` 映射为下游宏观模型使用的 `target_industries`

批量评分所有保留政策：

```bash
policy-poc score-excel --excel data/raw/your_screened_policies.xlsx
```

对第 1 条保留政策运行完整 PoC：

```bash
policy-poc analyze-excel --excel data/raw/your_screened_policies.xlsx --policy-index 0
```

输出文件位于 `data/processed/outputs/`，其中：

| 文件 | 说明 |
|------|------|
| `valid_policies.csv` | 保留政策清单，包含 `industry`、`target_industries` 和文本 |
| `valid_policies.jsonl` | 保留政策的结构化 JSONL |
| `policy_scores.csv` | 批量政策评分汇总表 |
| `policy_scores.jsonl` | 批量政策评分明细 JSONL |
| `policy_scores_detailed.json` | 政策文本、行业、证据和评分的完整明细 |
