"""产业链图谱分析模块 — 构建供应链网络并识别链主企业。

PoC 简化方案：
- 使用 networkx 无向图（不区分上下游方向）
- 链主识别使用 degree centrality（度中心性）：连接度越高的节点越可能是链主
- is_core 标记后续进入 customer_segmentation 用于分层提升

东方电气和成发科技在 synthetic_data 中被设计为高连接度节点，
因此大概率被识别为链主。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
            industry=row.get("industry", row.get("industry_code", "")),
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


def render_graph(
    graph: nx.Graph,
    core_ids: list[str],
    output_path: str | Path,
    figsize: tuple[int, int] = (18, 14),
    title: str = "供应链产业链图谱",
) -> str:
    """Render the supply-chain graph as a PNG image.

    Design:
    - Core (链主) nodes: large, red, with bold labels
    - Other nodes: smaller, light blue
    - Node labels: enterprise short names
    - Edge width: proportional to relationship

    Args:
        graph: The supply-chain networkx Graph.
        core_ids: List of customer_ids identified as chain leaders.
        output_path: File path for the output PNG.
        figsize: Figure size in inches.
        title: Chart title.

    Returns:
        The resolved output path string.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # CJK font setup
    _CJK_FONT = "Arial Unicode MS"
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = [_CJK_FONT, "Heiti SC", "PingFang SC", "STHeiti"]

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # ── Layout ──
    pos = nx.spring_layout(graph, seed=42, k=1.5, iterations=50)

    # ── Figure ──
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#f8f9fa")

    # ── Separate core vs non-core nodes ──
    core_nodes = [n for n in graph.nodes if n in core_ids]
    other_nodes = [n for n in graph.nodes if n not in core_ids]

    # ── Draw edges ──
    edge_widths = []
    for u, v in graph.edges:
        w = 0.5
        if u in core_ids or v in core_ids:
            w = 1.8
        edge_widths.append(w)

    nx.draw_networkx_edges(
        graph, pos,
        ax=ax,
        edge_color="#b0b0b0",
        width=edge_widths,
        alpha=0.6,
        style="solid",
    )

    # ── Draw non-core nodes ──
    if other_nodes:
        nx.draw_networkx_nodes(
            graph, pos,
            nodelist=other_nodes,
            ax=ax,
            node_size=400,
            node_color="#4ecdc4",
            edgecolors="#2a9d8f",
            linewidths=1.2,
            alpha=0.9,
        )

    # ── Draw core nodes (链主) ──
    if core_nodes:
        nx.draw_networkx_nodes(
            graph, pos,
            nodelist=core_nodes,
            ax=ax,
            node_size=900,
            node_color="#e63946",
            edgecolors="#8b0000",
            linewidths=2.5,
            alpha=1.0,
        )

    # ── Labels ──
    def _short_name(node_id):
        name = graph.nodes[node_id].get("customer_name", node_id)
        replacements = {
            "股份有限公司": "",
            "有限责任公司": "",
            "有限公司": "",
        }
        for old, new in replacements.items():
            name = name.replace(old, new)
        return name if len(name) <= 8 else name[:7] + "…"

    labels = {n: _short_name(n) for n in graph.nodes}

    # Core nodes: bold font
    label_fonts = {}
    for n in graph.nodes:
        label_fonts[n] = {
            "fontsize": 8 if n in core_ids else 6.5,
            "fontweight": "bold" if n in core_ids else "normal",
            "fontfamily": "Heiti SC",
        }

    for n, label_text in labels.items():
        x, y = pos[n]
        fs = 9 if n in core_ids else 6.5
        fw = "bold" if n in core_ids else "normal"
        color = "#8b0000" if n in core_ids else "#1a1a2e"
        ax.text(
            x, y + 0.045, label_text,
            fontsize=fs, fontweight=fw, color=color,
            horizontalalignment="center", verticalalignment="center",
            fontfamily="Arial Unicode MS",
        )

    # ── Legend ──
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e63946",
               markersize=14, label="链主企业"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4ecdc4",
               markersize=10, label="普通企业"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=10,
              framealpha=0.9, edgecolor="#ccc")

    ax.set_title(title, fontsize=16, fontweight="bold", pad=20)
    ax.axis("off")
    fig.tight_layout()

    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    return str(path.resolve())
