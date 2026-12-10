"""StellarGraph: Streamlit application.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stellar import classify, data, graph, hr, network_plot
from stellar.data import ID_COLUMN, LABEL_COLUMN, TYPE_NAME_COLUMN, TYPE_NAMES
from stellar.theme import TYPE_COLORS, style_figure

st.set_page_config(page_title="StellarGraph", page_icon="✨", layout="wide")

st.markdown(
    """
    <style>
      .stApp {
        background:
          radial-gradient(1px 1px at 12% 18%, rgba(255,255,255,.55) 50%, transparent 51%),
          radial-gradient(1px 1px at 72% 34%, rgba(255,255,255,.45) 50%, transparent 51%),
          radial-gradient(1.5px 1.5px at 38% 78%, rgba(200,215,255,.5) 50%, transparent 51%),
          radial-gradient(1px 1px at 88% 82%, rgba(255,255,255,.4) 50%, transparent 51%),
          radial-gradient(ellipse at top, #121a36 0%, #070b18 60%);
        background-attachment: fixed;
      }
      [data-testid="stMetric"] {
        background: rgba(17,24,44,.75); border: 1px solid rgba(122,162,255,.25);
        border-radius: 10px; padding: .6rem .8rem;
      }
      [data-testid="stSidebar"] { background: rgba(9,13,30,.96); }
      h1, h2, h3 { letter-spacing: .01em; }
      .sg-note { color: #aab3d6; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = ("Overview", "H–R Diagram", "Relationship Network", "Star Explorer", "Classifier", "Graph Theory")
FEATURE_LABELS = {"Temperature": "Temperature (log₁₀)", "L": "Luminosity (log₁₀)", "R": "Radius (log₁₀)",
                  "A_M": "Absolute magnitude"}


# ---------------------------------------------------------------------------- data and caching
@st.cache_data(show_spinner=False)
def load() -> tuple[pd.DataFrame, data.ValidationReport, pd.DataFrame, str]:
    path = data.resolve_dataset_path()
    raw = data.read_raw(path)
    report = data.validate_dataset(raw)
    if not report.ok:
        raise data.DatasetSchemaError("; ".join(report.errors))
    return data.prepare_dataset(raw), report, raw, str(path)


@st.cache_resource(show_spinner="Building the similarity graph…")
def get_graph(features: tuple[str, ...], mode: str, k: int, threshold: float) -> graph.GraphResult:
    df, *_ = load()
    return graph.build_graph(df, features=features, mode=mode, k=k, threshold=threshold)


@st.cache_data(show_spinner=False)
def get_layout(features: tuple[str, ...], mode: str, k: int, threshold: float, layout: str) -> dict:
    df, *_ = load()
    return network_plot.layout_positions(get_graph(features, mode, k, threshold).graph, df, layout)


@st.cache_data(show_spinner="Running hold-out evaluation…")
def run_holdout(features, mode, k, threshold, test_fraction, seed):
    df, *_ = load()
    return classify.holdout_evaluation(df, features, mode, k, threshold, test_fraction, seed)


try:
    DF, REPORT, RAW, DATA_PATH = load()
except data.DatasetNotFoundError as exc:
    st.error(f"**Dataset not found.** {exc}")
    st.info("Place the Kaggle Star Type Classification CSV at `Stars.csv` in the project root "
            f"(or `data/stars.csv`), or set the `{data.ENV_VAR}` environment variable to its path.")
    st.stop()
except (data.DatasetSchemaError, ValueError) as exc:
    st.error(f"**The dataset could not be used.** {exc}")
    st.stop()

ALL_IDS = DF[ID_COLUMN].tolist()
LOOKUP = DF.set_index(ID_COLUMN)

if "selected_id" not in st.session_state:
    st.session_state.selected_id = ALL_IDS[0]


def select_star(star_id: str | None) -> None:
    if star_id in LOOKUP.index:
        st.session_state.selected_id = star_id


# ---------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## ✨ StellarGraph")
    st.caption("Stellar classification with graph theory")
    page = st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")

    st.divider()
    st.markdown("### Graph construction")
    features = st.multiselect(
        "Similarity features",
        options=list(data.NUMERIC_COLUMNS),
        default=list(graph.DEFAULT_FEATURES),
        format_func=lambda f: FEATURE_LABELS[f],
        help="Physical measurements used to compare stars. Class labels are never used. "
             "Absolute magnitude is off by default because it is a rescaled log-luminosity.",
    )
    mode_label = st.radio(
        "Edge rule", ["k nearest neighbours", "Similarity threshold"],
        help="kNN links each star to its k most similar stars. Threshold links every pair whose "
             "similarity weight is at least τ.",
    )
    mode = "knn" if mode_label.startswith("k") else "threshold"
    k = st.slider("k (neighbours per star)", 1, 20, 5, disabled=mode != "knn")
    threshold = st.slider("τ (minimum weight)", 0.05, 0.99, 0.50, 0.01, disabled=mode != "threshold")
    st.caption("Weight w = exp(−d² / 2σ²) on standardised features.")

    st.divider()
    st.markdown(f"**Selected star:** `{st.session_state.selected_id}`")
    st.caption(f"Data: `{DATA_PATH}`")

if not features:
    st.warning("Choose at least one similarity feature in the sidebar to build the graph.")
    st.stop()

FEATS = tuple(features)
GR = get_graph(FEATS, mode, k, threshold)
G: nx.Graph = GR.graph


def star_picker(key: str, label: str = "Star ID") -> str:
    """Selectbox bound to the shared selected star; works on every page."""
    def _sync():
        select_star(st.session_state[key])

    st.session_state[key] = st.session_state.selected_id
    st.selectbox(label, ALL_IDS, key=key, on_change=_sync,
                 help="IDs are stable row positions in the CSV (STAR-000 is the first data row). "
                      "The dataset contains no real star names.")
    return st.session_state.selected_id


def plot_selection_callback(chart_key: str):
    def _cb():
        event = st.session_state.get(chart_key)
        try:
            points = event["selection"]["points"]
        except (KeyError, TypeError):
            return
        for point in points:
            custom = point.get("customdata")
            if custom:
                select_star(custom[0])
                return
    return _cb


def fmt(value: float) -> str:
    return f"{value:,.4g}" if abs(value) < 1e5 else f"{value:,.0f}"


# ---------------------------------------------------------------------------- pages
def page_overview():
    st.title("Dataset overview")
    st.markdown(
        "Kaggle **Star Type Classification** dataset, read directly from the project's CSV. "
        "Column names below are taken from the file itself."
    )
    c = st.columns(5)
    c[0].metric("Stars (rows)", len(RAW))
    c[1].metric("Columns", RAW.shape[1])
    c[2].metric("Missing values", int(RAW.isna().sum().sum()))
    c[3].metric("Duplicate rows", REPORT.duplicate_rows)
    c[4].metric("Star types", DF[LABEL_COLUMN].nunique())

    if REPORT.warnings:
        for w in REPORT.warnings:
            st.warning(w)
    else:
        st.success("Validation passed with no warnings.")

    st.subheader("Columns")
    cols = pd.DataFrame({
        "column": RAW.columns,
        "dtype": [str(t) for t in RAW.dtypes],
        "missing": [int(RAW[c].isna().sum()) for c in RAW.columns],
        "unique values": [int(RAW[c].nunique()) for c in RAW.columns],
        "meaning": [data.COLUMN_DESCRIPTIONS.get(c, "") for c in RAW.columns],
    })
    st.dataframe(cols, hide_index=True)

    summary = data.summarize(DF)
    st.subheader("Numeric ranges")
    st.dataframe(summary["numeric"].style.format("{:,.4g}"))

    left, right = st.columns(2)
    with left:
        st.subheader("Star type distribution")
        types = summary["types"]
        fig = go.Figure(go.Bar(x=types[TYPE_NAME_COLUMN], y=types["count"],
                               marker_color=[TYPE_COLORS[t] for t in types[LABEL_COLUMN]],
                               text=types["count"], textposition="outside"))
        fig.update_layout(height=340, yaxis_title="stars")
        st.plotly_chart(style_figure(fig))
    with right:
        st.subheader("Spectral class distribution")
        spec = summary["spectral"]
        fig = go.Figure(go.Bar(x=spec["Spectral_Class"], y=spec["count"], marker_color="#7aa2ff",
                               text=spec["count"], textposition="outside"))
        fig.update_layout(height=340, yaxis_title="stars", xaxis_title="O (hottest) → M (coolest)")
        st.plotly_chart(style_figure(fig))

    st.subheader("Colour labels")
    st.caption("Raw labels are kept as written in the file; the normalised column merges case, hyphen and spacing variants.")
    colours = DF.groupby(["Color_Normalized", "Color"]).size().rename("count").reset_index()
    st.dataframe(colours.sort_values(["Color_Normalized", "count"], ascending=[True, False]), hide_index=True)

    st.subheader("Data preview")
    n = st.slider("Rows to show", 5, len(DF), 15)
    st.dataframe(DF.head(n), hide_index=True)


def hr_controls(prefix: str) -> pd.DataFrame:
    """Filter widgets shared by the H–R page; returns the filtered frame."""
    c1, c2 = st.columns(2)
    types = c1.multiselect("Star types", list(TYPE_NAMES), default=list(TYPE_NAMES),
                           format_func=lambda t: f"{t} · {TYPE_NAMES[t]}", key=f"{prefix}_types")
    classes = c2.multiselect("Spectral classes", list(data.SPECTRAL_ORDER), default=list(data.SPECTRAL_ORDER),
                             key=f"{prefix}_spec")
    c3, c4 = st.columns(2)
    tmin, tmax = int(DF["Temperature"].min()), int(DF["Temperature"].max())
    t_range = c3.slider("Temperature (K)", tmin, tmax, (tmin, tmax), step=100, key=f"{prefix}_t")
    lmin, lmax = float(np.log10(DF["L"].min())), float(np.log10(DF["L"].max()))
    l_log = c4.slider("Luminosity, log₁₀(L/L☉)", round(lmin - 0.05, 1), round(lmax + 0.05, 1),
                      (round(lmin - 0.05, 1), round(lmax + 0.05, 1)), step=0.1, key=f"{prefix}_l")
    return hr.filter_stars(DF, types, classes, t_range, (10 ** l_log[0], 10 ** l_log[1]))


def page_hr():
    st.title("Hertzsprung–Russell diagram")
    st.markdown("Luminosity against surface temperature, with hotter stars on the left as in the standard "
                "H–R diagram. Marker size grows with radius. Click a star to select it.")
    filtered = hr_controls("hr")

    o1, o2, o3, o4 = st.columns(4)
    colour = o1.radio("Colour by", ["Star type", "Spectral class"], horizontal=True)
    auto_log = hr.should_use_log(DF["L"])
    log_l = o2.toggle("Log luminosity axis", value=auto_log,
                      help=f"Luminosity spans {DF['L'].max() / DF['L'].min():.1e}×, so a log axis is the default.")
    log_t = o3.toggle("Log temperature axis", value=True)
    show_sel = o4.toggle("Highlight selected star", value=True)

    if filtered.empty:
        st.info("No stars match these filters. Widen the temperature or luminosity range, or add types/classes.")
        return

    selected = st.session_state.selected_id if show_sel else None
    in_view = selected in set(filtered[ID_COLUMN]) if selected else False
    if show_sel and selected and not in_view:
        st.caption(f"The selected star {selected} is hidden by the current filters.")
    fig = hr.build_hr_figure(
        filtered,
        color_by="Spectral_Class" if colour == "Spectral class" else "Type",
        log_luminosity=log_l, log_temperature=log_t,
        highlight_id=selected if in_view else None,
        neighbour_ids=network_plot.neighbourhood_ids(G, selected) if in_view else None,
    )
    st.plotly_chart(fig, key="hr_chart", on_select=plot_selection_callback("hr_chart"), selection_mode="points")
    st.caption(f"Showing {len(filtered)} of {len(DF)} stars. Green rings mark the selected star's graph neighbours.")


def page_network():
    st.title("Stellar relationship network")
    st.markdown(
        "A weighted, undirected graph **G = (V, E, w)**: each vertex is a star, and an edge joins two stars "
        "that are physically similar. Weights come only from "
        + ", ".join(FEATURE_LABELS[f] for f in FEATS)
        + ". Reference types colour the nodes for display but play no part in building edges."
    )
    stats = graph.graph_statistics(G)
    c = st.columns(6)
    c[0].metric("Vertices |V|", stats["nodes"])
    c[1].metric("Edges |E|", stats["edges"])
    c[2].metric("Density", f"{stats['density']:.4f}", help="2|E| / (|V|(|V|−1))")
    c[3].metric("Components", stats["components"], help=f"Largest: {stats['largest_component']} stars")
    c[4].metric("Isolated vertices", stats["isolated"])
    c[5].metric("Mean degree", f"{stats['mean_degree']:.2f}", help=f"Max degree {stats['max_degree']}")

    left, right = st.columns([3, 2])
    with left:
        layout = st.radio("Layout", ["Force-directed", "H–R positions"], horizontal=True,
                          help="Force-directed pulls strongly connected stars together. "
                               "H–R positions place each star at (log T reversed, log L).")
        pos = get_layout(FEATS, mode, k, threshold, "hr" if layout == "H–R positions" else "spring")
        fig, drawn = network_plot.build_network_figure(G, DF, pos, st.session_state.selected_id)
        st.plotly_chart(fig, key="net_chart", on_select=plot_selection_callback("net_chart"), selection_mode="points")
        if drawn < stats["edges"]:
            st.caption(f"Drawing the {drawn:,} strongest of {stats['edges']:,} edges for speed; statistics use all edges.")
    with right:
        sel = star_picker("net_pick")
        info = graph.node_summary(G, sel)
        m = st.columns(3)
        m[0].metric("Degree", info["degree"])
        m[1].metric("Weighted degree", f"{info['weighted_degree']:.3f}")
        m[2].metric("Component size", info["component_size"])
        table = graph.neighbour_table(G, sel, DF)
        if table.empty:
            st.info("This star has no neighbours under the current rule (it is an isolated vertex). "
                    "Lower τ or switch to kNN to connect it.")
        else:
            st.dataframe(table.style.format({"weight": "{:.3f}", "distance": "{:.3f}", "L": "{:.4g}", "R": "{:.4g}"}),
                         hide_index=True, height=420)

    t1, t2, t3, t4 = st.tabs(["Degree distribution", "Connected components", "Adjacency matrix", "Isolated vertices"])
    with t1:
        deg = graph.degree_table(G)
        fig = go.Figure(go.Histogram(x=deg["degree"], marker_color="#7aa2ff", nbinsx=int(min(40, max(deg["degree"].max(), 1)))))
        fig.update_layout(height=320, xaxis_title="degree", yaxis_title="stars")
        st.plotly_chart(style_figure(fig))
        st.caption(f"Handshake lemma check: Σ deg(v) = {int(deg['degree'].sum())} = 2|E| = {2 * stats['edges']}.")
    with t2:
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        rows = []
        for i, comp in enumerate(comps):
            counts = pd.Series([G.nodes[n]["label"] for n in comp]).value_counts()
            rows.append({"component": i + 1, "size": len(comp),
                         "reference types inside": ", ".join(f"{TYPE_NAMES[t]} ({n})" for t, n in counts.items())})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    with t3:
        order = DF.sort_values([LABEL_COLUMN, ID_COLUMN])[ID_COLUMN].tolist()
        st.plotly_chart(network_plot.adjacency_heatmap(graph.adjacency_matrix(G, order)))
        st.caption("A[i][j] = w(i, j) if {i, j} ∈ E, else 0. The matrix is symmetric because the graph is undirected; "
                   "bright diagonal blocks show that similar stars mostly share a reference type.")
    with t4:
        iso = list(nx.isolates(G))
        if iso:
            st.dataframe(network_plot.subset_ids(DF, iso), hide_index=True)
        else:
            st.success("No isolated vertices: every star has at least one neighbour.")


def page_explorer():
    st.title("Star explorer")
    st.markdown("Search by record ID. The dataset has **no catalogue names**, so each star is identified by "
                "`STAR-NNN`, its row position in the CSV (STAR-000 is the first data row).")

    c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
    query = c1.text_input("Search ID", placeholder="e.g. STAR-042 or 42")
    types = c2.multiselect("Star types", list(TYPE_NAMES), format_func=lambda t: TYPE_NAMES[t])
    classes = c3.multiselect("Spectral classes", list(data.SPECTRAL_ORDER))
    colours = c4.multiselect("Colour (normalised)", sorted(DF["Color_Normalized"].unique()))

    results = DF
    if query.strip():
        q = query.strip().upper()
        if q.isdigit():
            q = f"STAR-{int(q):03d}"
        results = results[results[ID_COLUMN].str.upper().str.contains(q, regex=False)]
    if types:
        results = results[results[LABEL_COLUMN].isin(types)]
    if classes:
        results = results[results["Spectral_Class"].isin(classes)]
    if colours:
        results = results[results["Color_Normalized"].isin(colours)]

    st.caption(f"{len(results)} matching stars. Click a row to select it.")
    if results.empty:
        st.info("No stars match. Clear the search box or remove some filters.")
    else:
        shown = results[[ID_COLUMN, "Temperature", "L", "R", "A_M", "Color", "Spectral_Class", TYPE_NAME_COLUMN]]

        def _on_row():
            rows = st.session_state["explorer_table"]["selection"]["rows"]
            if rows:
                select_star(shown.iloc[rows[0]][ID_COLUMN])

        st.dataframe(shown, hide_index=True, height=260, key="explorer_table",
                     on_select=_on_row, selection_mode="single-row")

    st.divider()
    sel = star_picker("explorer_pick", "Selected star")
    star = LOOKUP.loc[sel]
    row_number = ALL_IDS.index(sel)

    left, right = st.columns([2, 3])
    with left:
        st.subheader(f"⭐ {sel}")
        st.caption(f"CSV data row {row_number + 1} (file line {row_number + 2})")
        props = pd.DataFrame({
            "property": ["Temperature", "Luminosity", "Radius", "Absolute magnitude", "Colour (raw)",
                         "Spectral class", "Reference type"],
            "value": [f"{star['Temperature']:,} K", f"{fmt(star['L'])} L☉", f"{fmt(star['R'])} R☉",
                      f"{star['A_M']:.2f}", star["Color"], star["Spectral_Class"],
                      f"{star[LABEL_COLUMN]} · {star[TYPE_NAME_COLUMN]}"],
        })
        st.dataframe(props, hide_index=True)
        info = graph.node_summary(G, sel)
        m = st.columns(3)
        m[0].metric("Degree", info["degree"])
        m[1].metric("Weighted degree", f"{info['weighted_degree']:.3f}")
        m[2].metric("Component", f"{info['component_size']} stars")
    with right:
        fig = hr.build_hr_figure(DF, highlight_id=sel, neighbour_ids=network_plot.neighbourhood_ids(G, sel), height=440)
        st.plotly_chart(fig, key="explorer_hr", on_select=plot_selection_callback("explorer_hr"), selection_mode="points")

    st.subheader("Graph neighbours")
    table = graph.neighbour_table(G, sel, DF)
    if table.empty:
        st.info("This star is isolated under the current graph settings.")
    else:
        st.dataframe(table.style.format({"weight": "{:.3f}", "distance": "{:.3f}", "L": "{:.4g}", "R": "{:.4g}"}),
                     hide_index=True)


def page_classifier():
    st.title("Weighted-neighbour classification")
    st.markdown(
        "For a target star *t*, each class *c* scores **Σ w(t, u)** over neighbours *u* ∈ N(*t*) whose reference "
        "type is *c*. The class with the highest score wins. The target's own label is never read."
    )
    sel = star_picker("clf_pick", "Star to classify")
    pred = classify.classify_node(G, sel)
    true_label = int(LOOKUP.at[sel, LABEL_COLUMN])

    c = st.columns(4)
    c[0].metric("Predicted type", pred.predicted_name)
    c[1].metric("Neighbours voting", len(pred.contributions))
    c[2].metric("Reference type", TYPE_NAMES[true_label], help="Shown for comparison only; not used in the vote.")
    if pred.predicted is None:
        c[3].metric("Result", "Unclassified")
    else:
        c[3].metric("Result", "✓ correct" if pred.predicted == true_label else "✗ incorrect")

    if pred.predicted is None:
        st.warning(pred.reason + " Lower τ or use kNN so it has neighbours to vote.")
    elif pred.tie:
        st.info(pred.reason)

    left, right = st.columns(2)
    with left:
        scores = pd.DataFrame({"type": [TYPE_NAMES[t] for t in pred.scores], "score": list(pred.scores.values()),
                               "code": list(pred.scores)})
        fig = go.Figure(go.Bar(x=scores["score"], y=scores["type"], orientation="h",
                               marker_color=[TYPE_COLORS[t] for t in scores["code"]],
                               text=[f"{s:.3f}" for s in scores["score"]], textposition="outside"))
        fig.update_layout(height=320, xaxis_title="sum of edge weights", yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_figure(fig))
    with right:
        if pred.contributions.empty:
            st.info("No contributing neighbours.")
        else:
            contrib = pred.contributions.copy()
            contrib["type"] = contrib[LABEL_COLUMN].map(TYPE_NAMES)
            st.dataframe(contrib[[ID_COLUMN, "type", "weight"]].style.format({"weight": "{:.3f}"}),
                         hide_index=True, height=320)

    st.divider()
    st.subheader("Evaluation")
    st.markdown(
        "**Hold-out (recommended):** a stratified split keeps each type's share. The feature scaler and σ are "
        "fitted on the training stars only, and each test star may connect only to training stars, so no test "
        "label can leak into a prediction. The current sidebar edge rule is used."
    )
    e1, e2, e3 = st.columns(3)
    test_fraction = e1.slider("Test fraction", 0.1, 0.5, 0.25, 0.05)
    seed = e2.number_input("Random seed", 0, 10_000, 42)
    repeats = e3.slider("Repeated splits (for spread)", 1, 30, 10)

    metrics, results = run_holdout(FEATS, mode, k, threshold, test_fraction, int(seed))
    m = st.columns(5)
    m[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    m[1].metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    m[2].metric("Coverage", f"{metrics['coverage']:.1%}", help="Share of test stars with at least one neighbour.")
    m[3].metric("Majority baseline", f"{metrics['majority_baseline']:.1%}")
    m[4].metric("Train / test", f"{metrics['train_size']} / {metrics['test_size']}")

    accs = [run_holdout(FEATS, mode, k, threshold, test_fraction, int(seed) + i)[0]["accuracy"] for i in range(repeats)]
    st.caption(f"Across {repeats} splits (seeds {int(seed)}–{int(seed) + repeats - 1}): accuracy "
               f"{np.mean(accs):.1%} ± {np.std(accs):.1%} (mean ± SD).")

    l, r = st.columns(2)
    with l:
        cm = metrics["confusion"]
        fig = go.Figure(go.Heatmap(z=cm.to_numpy(), x=[TYPE_NAMES.get(c, c) for c in cm.columns],
                                   y=[TYPE_NAMES[i] for i in cm.index], colorscale="Blues", text=cm.to_numpy(),
                                   texttemplate="%{text}", showscale=False))
        fig.update_layout(height=380, xaxis_title="predicted", yaxis_title="reference", yaxis_autorange="reversed")
        st.plotly_chart(style_figure(fig))
    with r:
        st.dataframe(metrics["per_class"].style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1": "{:.2f}"}),
                     hide_index=True)
        wrong = results[results["true"] != results["predicted"]]
        if not wrong.empty:
            st.caption("Misclassified or unclassified test stars:")
            st.dataframe(wrong, hide_index=True)

    loo = classify.leave_one_out(G)
    loo_metrics = classify.classification_metrics(loo["true"].tolist(), loo["predicted"].tolist())
    st.markdown(
        f"**Leave-one-out on the full graph:** accuracy {loo_metrics['accuracy']:.1%}, coverage "
        f"{loo_metrics['coverage']:.1%}. Each star is predicted from its neighbours only. Edges never use labels, "
        "but the scaler and σ saw every star's features, so the hold-out figure above is the stricter estimate."
    )
    with st.expander("Limitations"):
        st.markdown(
            "- 240 stars (40 per type) is small, so accuracy can move by several points between splits.\n"
            "- The reference types in this dataset are largely defined by the same luminosity, radius and "
            "temperature ranges used as features, which makes the task easier than classifying real survey data.\n"
            "- Brown and red dwarfs overlap in temperature and radius, and most errors are between those two.\n"
            "- With the threshold rule some stars have no neighbours and stay unclassified; this lowers coverage.\n"
            "- Results describe this dataset only and are not a validated astrophysical classifier."
        )


def page_theory():
    stats = graph.graph_statistics(G)
    n, m = stats["nodes"], stats["edges"]
    sel = st.session_state.selected_id
    info = graph.node_summary(G, sel)
    st.title("Graph theory behind StellarGraph")
    st.caption("Live numbers below use the graph currently configured in the sidebar.")
    st.markdown(f"""
**Vertices (V).** Each of the {n} stars is a vertex. A vertex carries its physical measurements; its reference type is
stored separately and is not used to build edges.

**Edges (E).** An edge {{u, v}} joins two physically similar stars. The graph is *simple* (no self-loops or repeated
edges) and *undirected*, so {{u, v}} = {{v, u}}. The current graph has |E| = {m}.

**Weighted graph.** Each edge has a weight w(u, v) ∈ (0, 1]. Features are log-scaled where they span many orders of
magnitude, then standardised to z-scores, and w = exp(−d² / 2σ²), where d is the Euclidean distance between the two
stars' feature vectors and σ = {GR.sigma:.3f} (the median distance from a star to its 5th nearest star).
Identical stars have w = 1, and w falls towards 0 as stars differ.

**Edge rules.** *Threshold:* E = {{ {{u, v}} : w(u, v) ≥ τ }}. *k-nearest neighbours:* each star links to its k most
similar stars, and the union of those choices is taken, so some stars end up with degree above k.

**Neighbourhood.** N(v) = {{ u : {{u, v}} ∈ E }}. The selected star {sel} has |N(v)| = {info['degree']}.

**Degree.** deg(v) = |N(v)|. The *weighted degree* (strength) is s(v) = Σ w(v, u) over u ∈ N(v); for {sel} it is
{info['weighted_degree']:.3f}. The **handshake lemma** gives Σ deg(v) = 2|E| = {2 * m}.

**Adjacency matrix.** A is the {n}×{n} matrix with A[i][j] = w(i, j) when {{i, j}} ∈ E and 0 otherwise. It is
symmetric (A = Aᵀ) because the graph is undirected, and it has a zero diagonal because there are no self-loops.
Row i sums to s(i).

**Connected components.** A component is a maximal set of vertices in which every pair is joined by a path. The current
graph has {stats['components']} component(s), the largest with {stats['largest_component']} stars, and
{stats['isolated']} isolated vertex(es) (degree 0).

**Graph density.** D = 2|E| / (|V|(|V|−1)) = {stats['density']:.4f}: the fraction of all possible edges that exist.
A complete graph has D = 1.

**Weighted-neighbour classification.** For a target t, score(c) = Σ w(t, u) over u ∈ N(t) with type(u) = c, and the
prediction is argmax₍c₎ score(c). Ties are broken by the strongest single edge and then the smallest class code.
A vertex with N(t) = ∅ is left unclassified. For evaluation, held-out stars may only connect to training stars, which
prevents label leakage.
""")


{
    "Overview": page_overview,
    "H–R Diagram": page_hr,
    "Relationship Network": page_network,
    "Star Explorer": page_explorer,
    "Classifier": page_classifier,
    "Graph Theory": page_theory,
}[page]()
