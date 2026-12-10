"""Weighted-neighbour voting classifier on the stellar similarity graph.

For a target star t with neighbourhood N(t), the score of class c is

    score(c) = Σ w(t, u)  over u in N(t) with label(u) = c

and the prediction is the class with the largest score. The target's own label is
never read. Ties are broken by the strongest single edge among the tied classes,
then by the smallest class code; ties are always reported. A star with no
neighbours is left unclassified rather than guessed.

Leakage prevention for evaluation: stars are split into training and held-out
sets (stratified by class). The feature scaler and σ are fitted on training stars
only, and each held-out star may only connect to training stars, so neither its
own label nor any other held-out label can influence its prediction.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from .data import ID_COLUMN, LABEL_COLUMN, TYPE_NAMES
from .graph import DEFAULT_FEATURES, default_sigma, fit_scaler, pairwise_distances, similarity_from_distance

TIE_TOLERANCE = 1e-12


@dataclass
class Prediction:
    predicted: int | None
    scores: dict[int, float]
    contributions: pd.DataFrame
    tie: bool = False
    tied_classes: list[int] = field(default_factory=list)
    reason: str = ""

    @property
    def predicted_name(self) -> str:
        if self.predicted is None:
            return "Unclassified"
        return TYPE_NAMES.get(self.predicted, str(self.predicted))


def weighted_vote(neighbours: Iterable[tuple[str, float, int]], classes: Sequence[int] | None = None) -> Prediction:
    """Vote from ``(neighbour_id, weight, neighbour_label)`` triples."""
    classes = list(classes) if classes is not None else sorted(TYPE_NAMES)
    rows = [{ID_COLUMN: nid, "weight": float(w), LABEL_COLUMN: int(lbl)} for nid, w, lbl in neighbours]
    contributions = pd.DataFrame(rows, columns=[ID_COLUMN, "weight", LABEL_COLUMN])
    scores = {c: 0.0 for c in classes}
    for row in rows:
        scores[row[LABEL_COLUMN]] = scores.get(row[LABEL_COLUMN], 0.0) + row["weight"]

    if contributions.empty:
        return Prediction(None, scores, contributions, reason="No neighbours: the star is isolated in this graph.")
    if all(s <= 0 for s in scores.values()):
        return Prediction(None, scores, contributions, reason="All neighbour weights are zero.")

    contributions = contributions.sort_values("weight", ascending=False, ignore_index=True)
    best = max(scores.values())
    tied = sorted(c for c, s in scores.items() if abs(s - best) <= TIE_TOLERANCE)
    if len(tied) == 1:
        return Prediction(tied[0], scores, contributions, reason="Highest total edge weight.")

    strongest = {c: contributions.loc[contributions[LABEL_COLUMN] == c, "weight"].max() for c in tied}
    top_edge = max(strongest.values())
    still_tied = sorted(c for c in tied if abs(strongest[c] - top_edge) <= TIE_TOLERANCE)
    winner = still_tied[0]
    reason = (
        f"Tie between classes {tied}; broken by the strongest single edge"
        + (" and then by the smallest class code." if len(still_tied) > 1 else ".")
    )
    return Prediction(winner, scores, contributions, tie=True, tied_classes=tied, reason=reason)


def classify_node(g: nx.Graph, node: str) -> Prediction:
    """Classify a vertex from its graph neighbours' labels (its own label is not read)."""
    neighbours = [(nb, data["weight"], g.nodes[nb]["label"]) for nb, data in g[node].items() if nb != node]
    return weighted_vote(neighbours)


def leave_one_out(g: nx.Graph) -> pd.DataFrame:
    """Predict every vertex from its neighbours. Labels are not used to build the graph."""
    rows = []
    for node in g.nodes:
        p = classify_node(g, node)
        rows.append({ID_COLUMN: node, "true": g.nodes[node]["label"], "predicted": p.predicted, "tie": p.tie})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["predicted"] = out["predicted"].astype(object)
    return out


def stratified_split(df: pd.DataFrame, test_fraction: float = 0.25, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split so each class keeps roughly the same share in train and test."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    test_idx = []
    for _, group in df.groupby(LABEL_COLUMN):
        n_test = int(round(len(group) * test_fraction))
        n_test = min(max(n_test, 1 if len(group) > 1 else 0), len(group) - 1)
        if n_test > 0:
            test_idx.extend(rng.choice(group.index.to_numpy(), size=n_test, replace=False).tolist())
    test = df.loc[sorted(test_idx)]
    train = df.drop(index=test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def predict_from_reference(
    train: pd.DataFrame,
    query: pd.DataFrame,
    features: Sequence[str] = DEFAULT_FEATURES,
    mode: str = "knn",
    k: int = 5,
    threshold: float = 0.5,
) -> list[Prediction]:
    """Classify ``query`` stars using only edges to ``train`` stars.

    The scaler and σ are fitted on ``train`` alone; labels of ``query`` are never read.
    """
    scaler = fit_scaler(train, features)
    x_train = scaler.transform(train)
    sigma = default_sigma(pairwise_distances(x_train))
    sim = similarity_from_distance(pairwise_distances(scaler.transform(query), x_train), sigma)

    train_ids = train[ID_COLUMN].to_numpy()
    train_labels = train[LABEL_COLUMN].to_numpy()
    predictions = []
    for row in sim:
        if mode == "knn":
            idx = np.argsort(-row, kind="stable")[: min(k, len(row))]
        elif mode == "threshold":
            idx = np.flatnonzero(row >= threshold)
        else:
            raise ValueError("mode must be 'threshold' or 'knn'")
        predictions.append(weighted_vote(zip(train_ids[idx], row[idx], train_labels[idx])))
    return predictions


def _as_label(value) -> int | None:
    """Convert a prediction to an int class code, or None when unclassified (None/NaN)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return int(value)


def classification_metrics(true: Sequence[int], predicted: Sequence[int | None], classes: Sequence[int] | None = None) -> dict:
    """Accuracy, coverage, macro-F1, per-class precision/recall/F1 and a confusion matrix.

    Unclassified predictions (None) count as wrong for accuracy and are reported as coverage.
    """
    classes = list(classes) if classes is not None else sorted(TYPE_NAMES)
    true = [int(t) for t in true]
    predicted = [_as_label(p) for p in predicted]
    n = len(true)
    covered = [p is not None for p in predicted]
    correct = [p is not None and p == t for t, p in zip(true, predicted)]

    labels = classes + ["Unclassified"]
    cm = pd.DataFrame(0, index=classes, columns=labels)
    for t, p in zip(true, predicted):
        cm.loc[t, "Unclassified" if p is None else p] += 1
    cm.index.name = "true"
    cm.columns.name = "predicted"

    per_class = []
    for c in classes:
        tp = int(cm.loc[c, c])
        fp = int(cm[c].sum() - tp)
        fn = int(cm.loc[c].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"class": c, "name": TYPE_NAMES.get(c, str(c)), "precision": precision,
                          "recall": recall, "f1": f1, "support": tp + fn})
    per_class_df = pd.DataFrame(per_class)

    majority = max((true.count(c) for c in set(true)), default=0)
    return {
        "n": n,
        "accuracy": sum(correct) / n if n else 0.0,
        "coverage": sum(covered) / n if n else 0.0,
        "accuracy_on_covered": (sum(correct) / sum(covered)) if any(covered) else 0.0,
        "macro_f1": float(per_class_df["f1"].mean()) if not per_class_df.empty else 0.0,
        "majority_baseline": majority / n if n else 0.0,
        "per_class": per_class_df,
        "confusion": cm,
    }


def holdout_evaluation(
    df: pd.DataFrame,
    features: Sequence[str] = DEFAULT_FEATURES,
    mode: str = "knn",
    k: int = 5,
    threshold: float = 0.5,
    test_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[dict, pd.DataFrame]:
    """Stratified hold-out evaluation; returns metrics and a per-star results table."""
    train, test = stratified_split(df, test_fraction, seed)
    preds = predict_from_reference(train, test, features, mode, k, threshold)
    results = pd.DataFrame(
        {
            ID_COLUMN: test[ID_COLUMN],
            "true": test[LABEL_COLUMN],
            "predicted": pd.Series([p.predicted for p in preds], dtype=object),
            "tie": [p.tie for p in preds],
            "neighbours": [len(p.contributions) for p in preds],
        }
    )
    metrics = classification_metrics(results["true"].tolist(), results["predicted"].tolist())
    metrics["train_size"] = len(train)
    metrics["test_size"] = len(test)
    return metrics, results
