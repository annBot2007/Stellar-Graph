"""Interactive Hertzsprung-Russell diagram built with Plotly."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .data import ID_COLUMN, SPECTRAL_ORDER, TYPE_NAME_COLUMN, TYPE_NAMES
from .theme import SPECTRAL_COLORS, TYPE_COLORS, style_figure

HOVER_COLUMNS = (ID_COLUMN, "Temperature", "L", "R", "A_M", "Color", "Spectral_Class", TYPE_NAME_COLUMN)


def should_use_log(values: pd.Series, ratio: float = 100.0) -> bool:
    """Use a log axis when all values are positive and span more than ``ratio`` (two decades)."""
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty or (values <= 0).any():
        return False
    return float(values.max() / values.min()) > ratio


def filter_stars(
    df: pd.DataFrame,
    types: Iterable[int] | None = None,
    spectral_classes: Iterable[str] | None = None,
    temperature_range: Sequence[float] | None = None,
    luminosity_range: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Return the rows matching every filter that is given (``None`` means no filter)."""
    mask = pd.Series(True, index=df.index)
    if types is not None:
        mask &= df["Type"].isin(list(types))
    if spectral_classes is not None:
        mask &= df["Spectral_Class"].isin(list(spectral_classes))
    if temperature_range is not None:
        lo, hi = temperature_range
        mask &= df["Temperature"].between(lo, hi)
    if luminosity_range is not None:
        lo, hi = luminosity_range
        mask &= df["L"].between(lo, hi)
    return df[mask]


def _hover_template() -> str:
    return (
        "<b>%{customdata[0]}</b><br>"
        "Temperature: %{customdata[1]:,} K<br>"
        "Luminosity: %{customdata[2]:.4g} L☉<br>"
        "Radius: %{customdata[3]:.4g} R☉<br>"
        "Abs. magnitude: %{customdata[4]:.2f}<br>"
        "Colour: %{customdata[5]}<br>"
        "Spectral class: %{customdata[6]}<br>"
        "Type: %{customdata[7]}<extra></extra>"
    )


def build_hr_figure(
    df: pd.DataFrame,
    color_by: str = "Type",
    log_luminosity: bool | None = None,
    log_temperature: bool = True,
    highlight_id: str | None = None,
    neighbour_ids: Iterable[str] | None = None,
    height: int = 620,
) -> go.Figure:
    """Scatter of luminosity against temperature, hotter stars on the left.

    ``color_by`` is "Type" or "Spectral_Class". ``log_luminosity=None`` picks automatically.
    ``highlight_id`` marks one star; ``neighbour_ids`` rings its graph neighbours.
    """
    if log_luminosity is None:
        log_luminosity = should_use_log(df["L"])

    fig = go.Figure()
    if color_by == "Spectral_Class":
        groups = [(c, df[df["Spectral_Class"] == c], SPECTRAL_COLORS.get(c, "#cccccc"), f"Class {c}")
                  for c in SPECTRAL_ORDER]
    else:
        groups = [(t, df[df["Type"] == t], TYPE_COLORS.get(t, "#cccccc"), f"{t} · {name}")
                  for t, name in TYPE_NAMES.items()]

    for _, part, colour, label in groups:
        if part.empty:
            continue
        fig.add_trace(
            go.Scattergl(
                x=part["Temperature"],
                y=part["L"],
                mode="markers",
                name=label,
                marker=dict(
                    color=colour,
                    size=np.clip(4 + 2.2 * np.log10(part["R"].to_numpy() + 1), 5, 18),
                    line=dict(width=0.5, color="rgba(255,255,255,0.35)"),
                    opacity=0.85,
                ),
                customdata=part[list(HOVER_COLUMNS)].to_numpy(),
                hovertemplate=_hover_template(),
            )
        )

    neighbour_ids = [n for n in (neighbour_ids or []) if n != highlight_id]
    if neighbour_ids:
        nb = df[df[ID_COLUMN].isin(neighbour_ids)]
        if not nb.empty:
            fig.add_trace(
                go.Scatter(
                    x=nb["Temperature"], y=nb["L"], mode="markers", name="Graph neighbours",
                    marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(width=2, color="#7cf2c8")),
                    customdata=nb[list(HOVER_COLUMNS)].to_numpy(),
                    hovertemplate=_hover_template(),
                )
            )

    if highlight_id is not None:
        sel = df[df[ID_COLUMN] == highlight_id]
        if not sel.empty:
            fig.add_trace(
                go.Scatter(
                    x=sel["Temperature"], y=sel["L"], mode="markers+text", name="Selected star",
                    text=sel[ID_COLUMN], textposition="top center",
                    textfont=dict(color="#ffffff", size=13),
                    marker=dict(symbol="star", size=24, color="#ffe066",
                                line=dict(width=1.5, color="#ffffff")),
                    customdata=sel[list(HOVER_COLUMNS)].to_numpy(),
                    hovertemplate=_hover_template(),
                )
            )

    fig.update_xaxes(
        title="Surface temperature (K) — hotter ←",
        type="log" if log_temperature else "linear",
        autorange="reversed",
    )
    fig.update_yaxes(
        title="Luminosity (L / L☉)" + (" — log scale" if log_luminosity else ""),
        type="log" if log_luminosity else "linear",
    )
    fig.update_layout(height=height, legend_title_text="Spectral class" if color_by == "Spectral_Class" else "Star type")
    return style_figure(fig)
