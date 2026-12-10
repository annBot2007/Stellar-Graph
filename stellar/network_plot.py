"""Plotly drawing of the stellar relationship network."""

from __future__ import annotations

from collections.abc import Iterable

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .data import ID_COLUMN, TYPE_NAMES
from .theme import TYPE_COLORS, style_figure

MAX_DRAWN_EDGES = 5000


def layout_positions(g: nx.Graph, df: pd.DataFrame, layout: str = "spring", seed: int = 7) -> dict[str, tuple[float, float]]:
    """Node coordinates: force-directed ("spring") or H–R positions ("hr")."""
    if layout == "hr":
        lookup = df.set_index(ID_COLUMN)
        # Negate log T so hotter stars sit on the left, as on the H–R diagram.
        return {n: (-float(np.log10(lookup.at[n, "Temperature"])), float(np.log10(lookup.at[n, "L"]))) for n in g.nodes}
    if g.number_of_edges() == 0:
        return nx.circular_layout(g)
    k = 1.5 / np.sqrt(max(g.number_of_nodes(), 1))
    return nx.spring_layout(g, weight="weight", seed=seed, k=k, iterations=80)


def _edge_trace(edges, pos, width, colour, name, show_legend=False):
    xs, ys = [], []
    for u, v in edges:
        xs += [pos[u][0], pos[v][0], None]
        ys += [pos[u][1], pos[v][1], None]
    return go.Scattergl(x=xs, y=ys, mode="lines", line=dict(width=width, color=colour),
                        hoverinfo="skip", name=name, showlegend=show_legend)


def build_network_figure(
    g: nx.Graph,
    df: pd.DataFrame,
    pos: dict[str, tuple[float, float]],
    selected: str | None = None,
    height: int = 640,
) -> tuple[go.Figure, int]:
    """Return the figure and the number of edges actually drawn (capped for speed)."""
    edges = sorted(g.edges(data="weight"), key=lambda e: e[2], reverse=True)
    drawn = edges[:MAX_DRAWN_EDGES]

    fig = go.Figure()
    # Three weight bands drawn with increasing opacity: stronger similarity, brighter edge.
    bands = [(0.0, 0.33, 0.10), (0.33, 0.66, 0.22), (0.66, 1.01, 0.42)]
    for lo, hi, alpha in bands:
        part = [(u, v) for u, v, w in drawn if lo <= w < hi]
        if part:
            fig.add_trace(_edge_trace(part, pos, 1, f"rgba(150,175,255,{alpha})", f"w in [{lo:.2f}, {min(hi, 1):.2f})"))

    if selected is not None and selected in g:
        sel_edges = [(selected, nb) for nb in g[selected]]
        if sel_edges:
            fig.add_trace(_edge_trace(sel_edges, pos, 2.5, "#7cf2c8", "Selected star's edges", True))

    lookup = df.set_index(ID_COLUMN)
    degree = dict(g.degree())
    strength = dict(g.degree(weight="weight"))
    for t, name in TYPE_NAMES.items():
        nodes = [n for n in g.nodes if g.nodes[n]["label"] == t]
        if not nodes:
            continue
        fig.add_trace(
            go.Scattergl(
                x=[pos[n][0] for n in nodes],
                y=[pos[n][1] for n in nodes],
                mode="markers",
                name=f"{t} · {name}",
                marker=dict(size=[6 + min(degree[n], 30) * 0.35 for n in nodes], color=TYPE_COLORS[t],
                            line=dict(width=0.5, color="rgba(255,255,255,0.4)")),
                customdata=[[n, degree[n], strength[n], lookup.at[n, "Temperature"], lookup.at[n, "L"],
                             lookup.at[n, "R"], name] for n in nodes],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Degree: %{customdata[1]}<br>"
                    "Weighted degree: %{customdata[2]:.3f}<br>T: %{customdata[3]:,} K<br>"
                    "L: %{customdata[4]:.4g} L☉<br>R: %{customdata[5]:.4g} R☉<br>"
                    "Reference type: %{customdata[6]}<extra></extra>"
                ),
            )
        )

    if selected is not None and selected in g:
        fig.add_trace(
            go.Scatter(
                x=[pos[selected][0]], y=[pos[selected][1]], mode="markers+text", text=[selected],
                textposition="top center", textfont=dict(color="#ffffff"), name="Selected star",
                marker=dict(symbol="star", size=22, color="#ffe066", line=dict(width=1.5, color="#ffffff")),
                hoverinfo="skip",
            )
        )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=height, legend_title_text="Node colour = reference type (display only)")
    return style_figure(fig), len(drawn)


def adjacency_heatmap(matrix: pd.DataFrame, height: int = 560) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(z=matrix.to_numpy(), x=matrix.columns, y=matrix.index, colorscale="Magma", zmin=0, zmax=1,
                   colorbar=dict(title="w"), hovertemplate="%{y} – %{x}<br>w = %{z:.3f}<extra></extra>")
    )
    fig.update_xaxes(showticklabels=False, title="Stars (ordered by reference type, then ID)")
    fig.update_yaxes(showticklabels=False, autorange="reversed")
    fig.update_layout(height=height)
    return style_figure(fig)


def neighbourhood_ids(g: nx.Graph, node: str | None) -> list[str]:
    if node is None or node not in g:
        return []
    return list(g[node])


def subset_ids(df: pd.DataFrame, ids: Iterable[str]) -> pd.DataFrame:
    ids = list(ids)
    return df[df[ID_COLUMN].isin(ids)]
