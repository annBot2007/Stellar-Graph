"""Stellar relationship network: a weighted, undirected similarity graph.

Vertices are stars. An edge {u, v} means u and v are physically similar, judged only
from numerical physical measurements. The reference label ``Type`` is attached to
nodes as an attribute for display and voting, but it never enters the distance or
weight calculation.

Pipeline
    1. Feature transform: log10 for quantities that span many orders of magnitude
       (Temperature, L, R); A_M is already logarithmic and is used as is.
    2. Standardise each feature to mean 0 and standard deviation 1 (z-scores), so no
       single unit dominates the distance.
    3. Euclidean distance d(u, v) in the standardised space.
    4. Gaussian similarity weight w(u, v) = exp(-d² / (2σ²)), which lies in (0, 1].
       σ defaults to the median distance from a star to its 5th nearest star.
    5. Edges: either all pairs with w >= threshold, or each star's k most similar
       stars (the union is taken, so the graph stays undirected).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from .data import ID_COLUMN, LABEL_COLUMN, NUMERIC_COLUMNS, TYPE_NAME_COLUMN

# Default features: temperature, luminosity and radius. A_M is optional because it is
# essentially a rescaled log-luminosity and would count luminosity twice.
DEFAULT_FEATURES = ("Temperature", "L", "R")
LOG_FEATURES = {"Temperature", "L", "R"}
FORBIDDEN_FEATURES = {LABEL_COLUMN, TYPE_NAME_COLUMN, "Spectral_Class", "Color", "Color_Normalized"}


@dataclass(frozen=True)
class Scaler:
    """Feature transform fitted on one set of stars and reusable on others."""

    features: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return (transform_features(df, self.features) - self.mean) / self.std


def check_features(features: Sequence[str]) -> tuple[str, ...]:
    """Reject empty, unknown, or label-derived features (prevents label leakage)."""
    features = tuple(features)
    if not features:
        raise ValueError("At least one feature is required.")
    leaked = [f for f in features if f in FORBIDDEN_FEATURES]
    if leaked:
        raise ValueError(f"Label or categorical columns cannot be similarity features: {leaked}")
    unknown = [f for f in features if f not in NUMERIC_COLUMNS]
    if unknown:
        raise ValueError(f"Unknown features: {unknown}. Allowed: {list(NUMERIC_COLUMNS)}")
    return features


def transform_features(df: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    """Apply log10 to wide-range positive features; leave the others unchanged."""
    cols = []
    for f in features:
        values = df[f].to_numpy(dtype=float)
        if f in LOG_FEATURES:
            if (values <= 0).any():
                raise ValueError(f"Feature '{f}' must be positive to take log10.")
            values = np.log10(values)
        cols.append(values)
    return np.column_stack(cols)


def fit_scaler(df: pd.DataFrame, features: Sequence[str] = DEFAULT_FEATURES) -> Scaler:
    features = check_features(features)
    x = transform_features(df, features)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std > 0, std, 1.0)  # a constant feature contributes nothing instead of dividing by 0
    return Scaler(features, mean, std)


def pairwise_distances(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Euclidean distance matrix between rows of ``a`` and rows of ``b`` (default ``a``)."""
    b = a if b is None else b
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


SIGMA_NEIGHBOUR_RANK = 5


def default_sigma(distances: np.ndarray, rank: int = SIGMA_NEIGHBOUR_RANK) -> float:
    """Local length scale: the median distance from each star to its ``rank``-th nearest star.

    Using a local scale (rather than the median of all pairwise distances) keeps weights
    spread across (0, 1] for nearby stars instead of crowding just below 1.
    Expects a square, symmetric distance matrix with zeros on the diagonal.
    """
    n = distances.shape[0]
    if n < 2:
        return 1.0
    rank = min(rank, n - 1)
    kth = np.sort(distances, axis=1)[:, rank]  # column 0 is the star itself
    kth = kth[kth > 0]
    return float(np.median(kth)) if kth.size else 1.0


def similarity_from_distance(distances: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian kernel: 1 for identical stars, approaching 0 as they become dissimilar."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return np.exp(-(distances ** 2) / (2.0 * sigma ** 2))


@dataclass
class GraphResult:
    graph: nx.Graph
    similarity: np.ndarray
    ids: list[str]
    scaler: Scaler
    sigma: float
    mode: str
    parameter: float


def select_edges(similarity: np.ndarray, mode: str, threshold: float = 0.5, k: int = 5) -> list[tuple[int, int, float]]:
    """Return (i, j, w) with i < j for a square similarity matrix."""
    n = similarity.shape[0]
    edges: dict[tuple[int, int], float] = {}
    if mode == "threshold":
        iu, ju = np.triu_indices(n, k=1)
        keep = similarity[iu, ju] >= threshold
        for i, j in zip(iu[keep], ju[keep]):
            edges[(int(i), int(j))] = float(similarity[i, j])
    elif mode == "knn":
        if k < 1:
            raise ValueError("k must be at least 1")
        sim = similarity.copy()
        np.fill_diagonal(sim, -np.inf)  # no self-loops
        k_eff = min(k, n - 1)
        for i in range(n):
            if k_eff <= 0:
                break
            # stable sort: ties are broken by lower index so results are reproducible
            order = np.argsort(-sim[i], kind="stable")[:k_eff]
            for j in order:
                a, b = (i, int(j)) if i < j else (int(j), i)
                edges[(a, b)] = float(similarity[a, b])
    else:
        raise ValueError("mode must be 'threshold' or 'knn'")
    return [(i, j, w) for (i, j), w in edges.items()]


def build_graph(
    df: pd.DataFrame,
    features: Sequence[str] = DEFAULT_FEATURES,
    mode: str = "knn",
    threshold: float = 0.5,
    k: int = 5,
    sigma: float | None = None,
) -> GraphResult:
    """Build the weighted, undirected stellar similarity graph."""
    scaler = fit_scaler(df, features)
    x = scaler.transform(df)
    dist = pairwise_distances(x)
    sigma = default_sigma(dist) if sigma is None else float(sigma)
    sim = similarity_from_distance(dist, sigma)

    ids = df[ID_COLUMN].tolist()
    g = nx.Graph()
    for idx, row in enumerate(df.itertuples(index=False)):
        g.add_node(
            ids[idx],
            label=int(getattr(row, LABEL_COLUMN)),
            type_name=getattr(row, TYPE_NAME_COLUMN),
            spectral_class=row.Spectral_Class,
        )
    for i, j, w in select_edges(sim, mode, threshold, k):
        g.add_edge(ids[i], ids[j], weight=w, distance=float(dist[i, j]))

    return GraphResult(g, sim, ids, scaler, sigma, mode, threshold if mode == "threshold" else k)


def graph_statistics(g: nx.Graph) -> dict[str, float | int]:
    """Whole-graph measures used on the network page."""
    n = g.number_of_nodes()
    m = g.number_of_edges()
    components = list(nx.connected_components(g)) if n else []
    degrees = [d for _, d in g.degree()]
    wdegrees = [d for _, d in g.degree(weight="weight")]
    return {
        "nodes": n,
        "edges": m,
        "density": nx.density(g) if n > 1 else 0.0,
        "components": len(components),
        "largest_component": max((len(c) for c in components), default=0),
        "isolated": nx.number_of_isolates(g),
        "mean_degree": float(np.mean(degrees)) if degrees else 0.0,
        "max_degree": int(max(degrees)) if degrees else 0,
        "mean_weighted_degree": float(np.mean(wdegrees)) if wdegrees else 0.0,
    }


def node_summary(g: nx.Graph, node: str) -> dict[str, float | int]:
    """Degree and weighted degree (strength) of one vertex, plus its component size."""
    return {
        "degree": int(g.degree(node)),
        "weighted_degree": float(g.degree(node, weight="weight")),
        "component_size": len(nx.node_connected_component(g, node)),
    }


def neighbour_table(g: nx.Graph, node: str, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Neighbours of ``node`` sorted by edge weight, with optional star properties."""
    rows = [
        {ID_COLUMN: nb, "weight": data["weight"], "distance": data["distance"]}
        for nb, data in g[node].items()
    ]
    table = pd.DataFrame(rows, columns=[ID_COLUMN, "weight", "distance"])
    if df is not None and not table.empty:
        props = df[[ID_COLUMN, "Temperature", "L", "R", "A_M", "Spectral_Class", TYPE_NAME_COLUMN]]
        table = table.merge(props, on=ID_COLUMN, how="left")
    return table.sort_values("weight", ascending=False, ignore_index=True)


def degree_table(g: nx.Graph) -> pd.DataFrame:
    return pd.DataFrame(
        {
            ID_COLUMN: list(g.nodes),
            "degree": [g.degree(n) for n in g.nodes],
            "weighted_degree": [g.degree(n, weight="weight") for n in g.nodes],
        }
    )


def adjacency_matrix(g: nx.Graph, order: Sequence[str] | None = None) -> pd.DataFrame:
    """Weighted adjacency matrix A with A[u, v] = w(u, v) and 0 where there is no edge."""
    order = list(order) if order is not None else list(g.nodes)
    a = nx.to_numpy_array(g, nodelist=order, weight="weight")
    return pd.DataFrame(a, index=order, columns=order)
