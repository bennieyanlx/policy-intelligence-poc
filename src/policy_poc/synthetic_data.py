"""模拟数据生成模块 — 为 PoC 提供可复现的假数据。

重要约定：
- 所有随机生成均使用固定的 random_seed，确保数据 deterministic（可复现）
- 所有金额字段默认单位为"万元人民币"
- 东方电气、成发科技被设计为高连接度企业（产业链链主），
  在 generate_supply_chain_edges 中分配 6-12 条边，普通企业 0-4 条边
- 行业统一使用中文标签（制造业、新型工业化等），不再使用C类行业代码
- 行业面板数据中各变量关系：
  - policy_intensity ↑ → credit_growth ↑（政策力度越高，信贷增速倾向越高）
  - policy_intensity ↑ → npl_rate ↓（政策力度越高，不良率倾向越低）
  - pmi ↑ → credit_growth ↑（经济景气度越高，信贷增速越高）
- 接入真实数据时，替换本模块即可，不影响下游流程
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from policy_poc.schemas import PolicyDocument

# ---------------------------------------------------------------------------
# Chinese industry labels (replaces C-class codes)
# ---------------------------------------------------------------------------

CHINESE_INDUSTRIES = [
    "制造业", "新型工业化", "智改数转",
    "数字经济", "人工智能", "5G",
    "新能源汽车", "动力电池产业",
    "新材料", "稀土", "化工", "能源化工",
    "装备制造",
]

# ---------------------------------------------------------------------------
# Policy document
# ---------------------------------------------------------------------------


def create_sample_policy_document() -> PolicyDocument:
    """Return the sample policy document used throughout the PoC."""
    text = (
        "为深入贯彻省委经济工作会议精神，加快构建我省现代化产业体系，"
        "推动高端能源装备重点产业链建圈强链，现制定以下政策措施：\n\n"
        "一、支持高端能源装备产业链上下游企业协同发展。\n"
        "鼓励链主企业带动配套企业入园发展，对入驻德阳高端装备产业园区的企业给予重点支持。\n\n"
        "二、加大企业技术改造专项补贴力度。\n"
        "对符合条件的链主及配套企业技术改造项目，给予最高补贴3.5%的财政支持。\n\n"
        "三、推动绿色信贷及贷款贴息政策落地。\n"
        "鼓励金融机构对高端能源装备企业提供优惠利率贷款，给予最高贴息2.2%的贷款支持。\n\n"
        "四、落实研发费用税收减免政策。\n"
        "对研发投入占营业收入比例超过3%的企业，按规定享受研发费用加计扣除和税收减免优惠。\n\n"
        "五、培育壮大链主企业。\n"
        "重点培育具备整机集成能力的链主企业，促进产业链上下游融通创新。\n\n"
        "本政策适用于四川省内注册的高端能源装备产业链企业，"
        "重点行业包括制造业、装备制造、新型工业化等。"
    )
    return PolicyDocument(
        policy_id="SC-2025-GDNY-001",
        title="四川省促进高端能源装备重点产业链建圈强链的若干政策措施",
        text=text,
        effective_date="2025-06-01",
        industry=["制造业", "装备制造", "新型工业化"],
        target_industries=["制造业", "装备制造", "新型工业化"],
    )


# ---------------------------------------------------------------------------
# Industry panel data
# ---------------------------------------------------------------------------


def generate_industry_panel_data(random_seed: int = 42) -> pd.DataFrame:
    """Generate synthetic monthly panel data using Chinese industry labels.

    Columns: period, industry, policy_intensity, pmi, credit_growth, npl_rate
    """
    rng = np.random.default_rng(random_seed)

    months = pd.date_range("2019-01-01", "2025-12-01", freq="MS")
    records: list[dict[str, Any]] = []

    # Per-industry baseline parameters (vary by industry for realism)
    base_params = {}
    for ind in CHINESE_INDUSTRIES:
        base_params[ind] = {
            "base_pmi": rng.uniform(48, 52),
            "base_policy": rng.uniform(2, 6),
            "base_credit": rng.uniform(0.04, 0.10),
            "base_npl": rng.uniform(0.003, 0.008),
        }

    for month in months:
        shared_shock = rng.normal(0, 0.005)  # common macro shock
        for ind in CHINESE_INDUSTRIES:
            bp = base_params[ind]
            # policy_intensity: base + random walk style noise
            policy_intensity = bp["base_policy"] + rng.normal(0, 0.8)
            policy_intensity = max(0, min(10, policy_intensity))

            # PMI: base + noise
            pmi = bp["base_pmi"] + rng.normal(0, 1.5)
            pmi = max(40, min(60, pmi))

            # credit_growth correlated with policy_intensity and pmi
            credit_growth = (
                bp["base_credit"]
                + 0.005 * (policy_intensity - bp["base_policy"])
                + 0.001 * (pmi - bp["base_pmi"])
                + shared_shock
                + rng.normal(0, 0.005)
            )
            credit_growth = max(0.005, min(0.20, credit_growth))

            # npl_rate negatively correlated with policy_intensity, positively with credit_growth
            npl_rate = (
                bp["base_npl"]
                - 0.0004 * (policy_intensity - bp["base_policy"])
                + 0.01 * credit_growth
                + shared_shock
                + rng.normal(0, 0.0005)
            )
            npl_rate = max(0.0005, min(0.05, npl_rate))

            period_str = month.strftime("%Y-%m")
            records.append(
                {
                    "period": period_str,
                    "industry": ind,
                    "policy_intensity": round(policy_intensity, 4),
                    "pmi": round(pmi, 2),
                    "credit_growth": round(credit_growth, 6),
                    "npl_rate": round(npl_rate, 6),
                }
            )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Customer data
# ---------------------------------------------------------------------------


def generate_customers(random_seed: int = 42) -> pd.DataFrame:
    """Generate ~30 enterprises with a mix of existing/new customers.

    Key named enterprises are designed to be supply-chain hubs.
    """
    rng = np.random.default_rng(random_seed)

    # Named enterprises — designed as likely chain leaders
    named = [
        {
            "customer_id": "C001",
            "customer_name": "东方电气股份有限公司",
            "industry": "装备制造",
            "industry_code": "装备制造",
            "is_existing_customer": True,
            "is_specialized_enterprise": True,
            "park_name": "德阳高端装备产业园区",
            "equipment_investment": 8000.0,
            "last_year_profit": 15000.0,
        },
        {
            "customer_id": "C002",
            "customer_name": "成发科技股份有限公司",
            "industry": "装备制造",
            "industry_code": "装备制造",
            "is_existing_customer": True,
            "is_specialized_enterprise": True,
            "park_name": "成都航空航天产业园",
            "equipment_investment": 5000.0,
            "last_year_profit": 8000.0,
        },
        {
            "customer_id": "C003",
            "customer_name": "德阳重装设备有限公司",
            "industry": "制造业",
            "industry_code": "制造业",
            "is_existing_customer": True,
            "is_specialized_enterprise": True,
            "park_name": "德阳高端装备产业园区",
            "equipment_investment": 3000.0,
            "last_year_profit": 4000.0,
        },
        {
            "customer_id": "C004",
            "customer_name": "四川环保装备有限公司",
            "industry": "制造业",
            "industry_code": "制造业",
            "is_existing_customer": True,
            "is_specialized_enterprise": True,
            "park_name": "成都环保产业园",
            "equipment_investment": 2000.0,
            "last_year_profit": 2500.0,
        },
        {
            "customer_id": "C005",
            "customer_name": "德阳精密零部件厂",
            "industry": "制造业",
            "industry_code": "制造业",
            "is_existing_customer": True,
            "is_specialized_enterprise": False,
            "park_name": "德阳高端装备产业园区",
            "equipment_investment": 800.0,
            "last_year_profit": 600.0,
        },
        {
            "customer_id": "C006",
            "customer_name": "四川华西贸易有限公司",
            "industry": "制造业",
            "industry_code": "制造业",
            "is_existing_customer": True,
            "is_specialized_enterprise": False,
            "park_name": "成都高新区",
            "equipment_investment": 50.0,
            "last_year_profit": 200.0,
        },
    ]

    # Generate additional synthetic enterprises
    additional = []
    parks = [
        "德阳高端装备产业园区",
        "成都高新区",
        "绵阳科技城",
        "成都环保产业园",
        "泸州临港产业园",
    ]
    prefixes = [
        "德阳", "成都", "绵阳", "泸州", "四川",
    ]
    suffixes = [
        "机械制造", "装备技术", "新材料", "精密加工", "自动化设备",
        "环保科技", "能源科技", "智能装备",
    ]

    for i in range(24):
        cust_id = f"C{len(named) + i + 1:03d}"
        name_prefix = rng.choice(prefixes)
        name_suffix = rng.choice(suffixes)
        name = f"{name_prefix}{name_suffix}{'有限公司' if rng.random() > 0.3 else '有限责任公司'}"

        is_existing = rng.random() < 0.5  # ~12 additional existing
        industry_label = rng.choice(CHINESE_INDUSTRIES)

        additional.append(
            {
                "customer_id": cust_id,
                "customer_name": name,
                "industry": industry_label,
                "industry_code": industry_label,
                "is_existing_customer": is_existing,
                "is_specialized_enterprise": rng.random() < 0.35,
                "park_name": rng.choice(parks),
                "equipment_investment": round(rng.uniform(20, 5000), 1),
                "last_year_profit": round(rng.uniform(-100, 5000), 1),
            }
        )

    all_customers = named + additional
    df = pd.DataFrame(all_customers)
    return df


# ---------------------------------------------------------------------------
# Loan data
# ---------------------------------------------------------------------------


def generate_loans(customers: pd.DataFrame, random_seed: int = 42) -> pd.DataFrame:
    """Generate loan records for existing (is_existing_customer=True) customers."""
    rng = np.random.default_rng(random_seed)
    existing = customers[customers["is_existing_customer"]].copy()

    records: list[dict[str, Any]] = []
    for _, row in existing.iterrows():
        # Larger companies get larger loans
        scale = row["equipment_investment"] + max(row["last_year_profit"], 0)
        scale = max(scale, 100)

        loan_balance = round(rng.uniform(0.3, 1.2) * scale, 1)
        interest_rate = round(rng.uniform(3.5, 6.5), 2)
        credit_limit = round(loan_balance * rng.uniform(1.1, 1.8), 1)

        records.append(
            {
                "customer_id": row["customer_id"],
                "loan_balance": loan_balance,
                "interest_rate": interest_rate,
                "credit_limit": credit_limit,
            }
        )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Supply-chain edges
# ---------------------------------------------------------------------------


def generate_supply_chain_edges(
    customers: pd.DataFrame, random_seed: int = 42
) -> pd.DataFrame:
    """Generate supply-chain relationships.

    Named enterprises (C001 东方电气, C002 成发科技) are designed to have
    higher connectivity so they emerge as chain leaders in graph analysis.
    """
    rng = np.random.default_rng(random_seed)
    customer_ids = customers["customer_id"].tolist()
    n = len(customer_ids)

    edges: list[dict[str, str]] = []
    id_to_idx = {cid: i for i, cid in enumerate(customer_ids)}

    # Hub indices: C001=0, C002=1 (first two named enterprises)
    hub_indices = {0, 1}

    for i, source in enumerate(customer_ids):
        # Number of connections: hubs get more
        if i in hub_indices:
            n_connections = rng.integers(6, 12)
        else:
            n_connections = rng.integers(0, 4)

        # Pick candidate targets (not self)
        candidates = [j for j in range(n) if j != i]
        if len(candidates) > n_connections:
            targets = rng.choice(candidates, size=n_connections, replace=False)
        else:
            targets = candidates

        for t in targets:
            # Avoid duplicate undirected edges, store only i < t
            if i < t:
                relation = rng.choice(["supplier", "client", "partner"])
                edges.append(
                    {
                        "source_customer_id": source,
                        "target_customer_id": customer_ids[t],
                        "relation_type": relation,
                    }
                )
            elif t < i:
                # Check if reverse edge already added
                rev = [
                    e
                    for e in edges
                    if e["target_customer_id"] == source
                    and e["source_customer_id"] == customer_ids[t]
                ]
                if not rev:
                    relation = rng.choice(["supplier", "client", "partner"])
                    edges.append(
                        {
                            "source_customer_id": source,
                            "target_customer_id": customer_ids[t],
                            "relation_type": relation,
                        }
                    )

    return pd.DataFrame(edges)
