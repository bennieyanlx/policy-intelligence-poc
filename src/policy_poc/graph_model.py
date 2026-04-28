"""产业链图谱分析模块 — 构建供应链网络并识别链主企业。

PoC 简化方案：
- 使用 networkx 无向图（不区分上下游方向）
- 链主识别使用 degree centrality（度中心性）：连接度越高的节点越可能是链主
- is_core 标记后续进入 customer_segmentation 用于分层提升

东方电气和成发科技在 synthetic_data 中被设计为高连接度节点，
因此大概率被识别为链主。
"""

from __future__ import annotations

import networkx as nx
import pandas as pd


def build_supply_chain_graph(
    customers_df: pd.DataFrame, edges_df: pd.DataFrame
) -> nx.Graph:
    """Build an undirected supply-chain graph with node attributes.

    Args:
        customers_df: Customer master data.
        edges_df: Supply-chain edges (columns: source_customer_id, target_customer_id, relation_type).

    Returns:
        A networkx.Graph with enterprise nodes and supply-chain edges.
    """
    G = nx.Graph()

    # Add nodes with attributes
    for _, row in customers_df.iterrows():
        G.add_node(
            row["customer_id"],
            customer_name=row["customer_name"],
            industry_code=row.get("industry_code", ""),
            is_existing_customer=row.get("is_existing_customer", False),
        )

    # Add edges
    for _, row in edges_df.iterrows():
        G.add_edge(
            row["source_customer_id"],
            row["target_customer_id"],
            relation_type=row.get("relation_type", "supplier"),
        )

    return G


def compute_core_enterprises(graph: nx.Graph, top_n: int = 2) -> list[str]:
    """通过度中心性识别链主企业。

    度中心性 = 节点连接数 / (总节点数 - 1)，反映企业在供应链中的连接广度。
    连接度越高的节点，通常是整机集成或平台型链主企业。

    Args:
        graph: 供应链接图。
        top_n: 返回前 N 个链主。

    Returns:
        度中心性最高的 customer_id 列表。
    """
    centrality = nx.degree_centrality(graph)
    sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
    return [node for node, _ in sorted_nodes[:top_n]]


def enrich_customers_with_graph_features(
    customers_df: pd.DataFrame, core_customer_ids: list[str]
) -> pd.DataFrame:
    """Add is_core flag to customer DataFrame.

    Args:
        customers_df: Customer data.
        core_customer_ids: List of customer_ids identified as chain leaders.

    Returns:
        DataFrame with new boolean column `is_core`.
    """
    df = customers_df.copy()
    df["is_core"] = df["customer_id"].isin(core_customer_ids)
    return df
