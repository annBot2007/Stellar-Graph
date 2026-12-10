import networkx as nx
import numpy as np
import pandas as pd
import pytest

from stellar import classify, graph


def test_vote_sums_weights_per_class():
    p = classify.weighted_vote([("a", 0.9, 1), ("b", 0.4, 2), ("c", 0.3, 2)])
    assert p.scores[1] == pytest.approx(0.9)
    assert p.scores[2] == pytest.approx(0.7)
    assert p.predicted == 1 and not p.tie


def test_weight_beats_majority_count():
    p = classify.weighted_vote([("a", 0.95, 3), ("b", 0.2, 4), ("c", 0.2, 4), ("d", 0.2, 4)])
    assert p.predicted == 3


def test_no_neighbours_is_unclassified():
    p = classify.weighted_vote([])
    assert p.predicted is None and p.predicted_name == "Unclassified"
    assert "No neighbours" in p.reason


def test_zero_weights_unclassified():
    assert classify.weighted_vote([("a", 0.0, 1)]).predicted is None


def test_tie_broken_by_strongest_edge():
    p = classify.weighted_vote([("a", 0.6, 1), ("b", 0.5, 2), ("c", 0.1, 2)])
    assert p.tie and p.tied_classes == [1, 2]
    assert p.predicted == 1  # 0.6 beats 0.5


def test_full_tie_broken_by_smallest_class():
    p = classify.weighted_vote([("a", 0.5, 4), ("b", 0.5, 2)])
    assert p.tie and p.predicted == 2


def test_classify_node_ignores_own_label():
    g = nx.Graph()
    g.add_node("t", label=5)
    g.add_node("u", label=1)
    g.add_node("v", label=1)
    g.add_edge("t", "u", weight=0.8)
    g.add_edge("t", "v", weight=0.7)
    p = classify.classify_node(g, "t")
    assert p.predicted == 1
    assert "t" not in p.contributions["star_id"].tolist()


def test_isolated_node_unclassified():
    g = nx.Graph()
    g.add_node("t", label=0)
    assert classify.classify_node(g, "t").predicted is None


def test_stratified_split_disjoint_and_balanced(real_df):
    train, test = classify.stratified_split(real_df, 0.25, seed=0)
    assert set(train["star_id"]).isdisjoint(test["star_id"])
    assert len(train) + len(test) == len(real_df)
    assert test["Type"].value_counts().to_dict() == {t: 10 for t in range(6)}


def test_split_is_reproducible(real_df):
    a = classify.stratified_split(real_df, 0.25, seed=3)[1]["star_id"].tolist()
    b = classify.stratified_split(real_df, 0.25, seed=3)[1]["star_id"].tolist()
    assert a == b


def test_split_rejects_bad_fraction(real_df):
    with pytest.raises(ValueError):
        classify.stratified_split(real_df, 1.0)


def test_query_labels_never_used(real_df):
    """Scrambling the held-out labels must not change any prediction."""
    train, test = classify.stratified_split(real_df, 0.25, seed=1)
    scrambled = test.copy()
    scrambled["Type"] = np.random.default_rng(0).permutation(scrambled["Type"].to_numpy())
    a = [p.predicted for p in classify.predict_from_reference(train, test)]
    b = [p.predicted for p in classify.predict_from_reference(train, scrambled)]
    assert a == b


def test_predictions_only_use_training_neighbours(real_df):
    train, test = classify.stratified_split(real_df, 0.25, seed=2)
    preds = classify.predict_from_reference(train, test, k=5)
    train_ids = set(train["star_id"])
    for p in preds:
        assert set(p.contributions["star_id"]) <= train_ids
        assert len(p.contributions) == 5


def test_threshold_mode_can_leave_stars_unclassified(real_df):
    train, test = classify.stratified_split(real_df, 0.25, seed=0)
    preds = classify.predict_from_reference(train, test, mode="threshold", threshold=0.999)
    assert any(p.predicted is None for p in preds)


def test_metrics_definitions():
    m = classify.classification_metrics([0, 0, 1, 1], [0, 1, 1, None], classes=[0, 1])
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["coverage"] == pytest.approx(0.75)
    assert m["accuracy_on_covered"] == pytest.approx(2 / 3)
    assert m["confusion"].loc[1, "Unclassified"] == 1
    pc = m["per_class"].set_index("class")
    assert pc.loc[0, "precision"] == 1.0 and pc.loc[0, "recall"] == 0.5


def test_metrics_accept_nan_as_unclassified():
    m = classify.classification_metrics([0, 1], pd.Series([0, np.nan]), classes=[0, 1])
    assert m["coverage"] == 0.5


def test_holdout_beats_baseline(real_df):
    metrics, results = classify.holdout_evaluation(real_df, mode="knn", k=5, seed=42)
    assert metrics["test_size"] == len(results) == 60
    assert metrics["coverage"] == 1.0
    assert metrics["accuracy"] > metrics["majority_baseline"] + 0.5


def test_leave_one_out_runs(real_df):
    g = graph.build_graph(real_df, mode="knn", k=5).graph
    loo = classify.leave_one_out(g)
    assert len(loo) == len(real_df)
    assert loo["predicted"].notna().all()
