"""Shared colours and Plotly styling for the dark, astronomy-inspired interface."""

from __future__ import annotations

import plotly.graph_objects as go

# Colours chosen for readability on a dark background; they are not physical star colours.
TYPE_COLORS = {
    0: "#c47a4a",  # Brown Dwarf
    1: "#ff5d5d",  # Red Dwarf
    2: "#e8ecff",  # White Dwarf
    3: "#ffd166",  # Main Sequence
    4: "#4cc9f0",  # Supergiant
    5: "#b48cff",  # Hypergiant
}
SPECTRAL_COLORS = {
    "O": "#6f8cff",
    "B": "#8fb4ff",
    "A": "#d6e2ff",
    "F": "#fff4d6",
    "G": "#ffe08a",
    "K": "#ffb05c",
    "M": "#ff6b5b",
}

BACKGROUND = "#070b18"
PANEL = "#11182c"
GRID = "rgba(140,160,220,0.12)"
TEXT = "#e6e9f5"


def style_figure(fig: go.Figure) -> go.Figure:
    """Apply the app's dark style to a Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=BACKGROUND,
        font=dict(color=TEXT),
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(bgcolor="rgba(17,24,44,0.7)", bordercolor="rgba(140,160,220,0.25)", borderwidth=1),
        hoverlabel=dict(bgcolor=PANEL),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig
