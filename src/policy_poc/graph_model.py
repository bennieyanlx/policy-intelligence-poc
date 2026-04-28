"""Graph analysis — supply-chain graph construction and chain-leader detection.

Uses networkx for graph operations.  PoC uses an undirected graph.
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
    """Identify chain-leader enterprises by degree centrality.

    Args:
        graph: Supply-chain graph.
        top_n: Number of top enterprises to return.

    Returns:
        List of customer_ids with highest degree centrality.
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
