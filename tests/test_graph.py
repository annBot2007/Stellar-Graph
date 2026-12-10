import networkx as nx
import numpy as np
import pytest

from stellar import graph


def test_similarity_bounds_and_monotonic():
    d = np.array([[0.0, 1.0, 2.0]])
    w = graph.similarity_from_distance(d, sigma=1.0)
    assert w[0, 0] == 1.0
    assert 0 < w[0, 2] < w[0, 1] < 1


def test_similarity_rejects_bad_sigma():
    with pytest.raises(ValueError):
        graph.similarity_from_distance(np.zeros((2, 2)), 0)


def test_pairwise_distances_symmetric_zero_diagonal():
    x = np.random.default_rng(0).normal(size=(10, 3))
    d = graph.pairwise_distances(x)
    assert np.allclose(d, d.T) and np.allclose(np.diag(d), 0)


def test_scaler_standardises(tiny_df):
    s = graph.fit_scaler(tiny_df)
    z = s.transform(tiny_df)
    assert np.allclose(z.mean(axis=0), 0) and np.allclose(z.std(axis=0), 1)


def test_constant_feature_does_not_divide_by_zero(tiny_df):
    df = tiny_df.copy()
    df["R"] = 1.0
    z = graph.fit_scaler(df).transform(df)
    assert np.isfinite(z).all()


@pytest.mark.parametrize("bad", [("Type",), ("Spectral_Class",), ("Color",), ("Type_Name",), ("Temperature", "Type")])
def test_label_columns_cannot_be_features(tiny_df, bad):
    with pytest.raises(ValueError):
        graph.build_graph(tiny_df, features=bad)


def test_empty_or_unknown_features_rejected(tiny_df):
    with pytest.raises(ValueError):
        graph.build_graph(tiny_df, features=())
    with pytest.raises(ValueError):
        graph.build_graph(tiny_df, features=("Mass",))


def test_graph_ignores_labels(tiny_df):
    """Changing every label must not change a single edge or weight."""
    shuffled = tiny_df.copy()
    shuffled["Type"] = shuffled["Type"].iloc[::-1].to_numpy()
    a = graph.build_graph(tiny_df, mode="knn", k=2)
    b = graph.build_graph(shuffled, mode="knn", k=2)
    assert sorted(a.graph.edges(data="weight")) == sorted(b.graph.edges(data="weight"))


def test_graph_is_simple_and_undirected(real_df):
    g = graph.build_graph(real_df, mode="knn", k=5).graph
    assert isinstance(g, nx.Graph) and not g.is_directed()
    assert nx.number_of_selfloops(g) == 0
    assert g.number_of_nodes() == len(real_df)
    for _, _, w in g.edges(data="weight"):
        assert 0 < w <= 1


def test_knn_minimum_degree(real_df):
    g = graph.build_graph(real_df, mode="knn", k=4).graph
    assert min(d for _, d in g.degree()) >= 4
    assert nx.number_of_isolates(g) == 0


def test_knn_k_larger_than_graph(tiny_df):
    g = graph.build_graph(tiny_df, mode="knn", k=50).graph
    assert g.number_of_edges() == 6 * 5 // 2  # complete graph K6


def test_threshold_edges_respect_threshold(real_df):
    res = graph.build_graph(real_df, mode="threshold", threshold=0.6)
    assert all(w >= 0.6 for _, _, w in res.graph.edges(data="weight"))
    # every pair at or above the threshold is present
    sim = res.similarity
    iu, ju = np.triu_indices(len(res.ids), 1)
    assert res.graph.number_of_edges() == int((sim[iu, ju] >= 0.6).sum())


def test_higher_threshold_gives_subgraph(real_df):
    lo = graph.build_graph(real_df, mode="threshold", threshold=0.4).graph
    hi = graph.build_graph(real_df, mode="threshold", threshold=0.8).graph
    assert set(hi.edges) <= set(lo.edges)


def test_threshold_one_isolates_distinct_stars(tiny_df):
    g = graph.build_graph(tiny_df, mode="threshold", threshold=1.0).graph
    assert g.number_of_edges() == 0
    stats = graph.graph_statistics(g)
    assert stats["isolated"] == 6 and stats["components"] == 6 and stats["density"] == 0


def test_tiny_graph_finds_two_clusters(tiny_df):
    g = graph.build_graph(tiny_df, mode="knn", k=2).graph
    comps = sorted(sorted(c) for c in nx.connected_components(g))
    assert comps == [["STAR-000", "STAR-001", "STAR-002"], ["STAR-003", "STAR-004", "STAR-005"]]


def test_invalid_mode_and_k(tiny_df):
    with pytest.raises(ValueError):
        graph.build_graph(tiny_df, mode="star")
    with pytest.raises(ValueError):
        graph.build_graph(tiny_df, mode="knn", k=0)


def test_statistics_match_definitions(real_df):
    g = graph.build_graph(real_df, mode="knn", k=5).graph
    s = graph.graph_statistics(g)
    n, m = s["nodes"], s["edges"]
    assert s["density"] == pytest.approx(2 * m / (n * (n - 1)))
    assert sum(d for _, d in g.degree()) == 2 * m  # handshake lemma
    assert s["components"] == nx.number_connected_components(g)


def test_adjacency_matrix_symmetric(real_df):
    g = graph.build_graph(real_df, mode="knn", k=3).graph
    a = graph.adjacency_matrix(g).to_numpy()
    assert np.allclose(a, a.T) and np.allclose(np.diag(a), 0)
    strengths = dict(g.degree(weight="weight"))
    assert np.allclose(a.sum(axis=1), [strengths[n] for n in g.nodes])


def test_node_summary_and_neighbour_table(real_df):
    g = graph.build_graph(real_df, mode="knn", k=5).graph
    info = graph.node_summary(g, "STAR-000")
    table = graph.neighbour_table(g, "STAR-000", real_df)
    assert info["degree"] == len(table)
    assert info["weighted_degree"] == pytest.approx(table["weight"].sum())
    assert table["weight"].is_monotonic_decreasing


def test_default_sigma_small_inputs():
    assert graph.default_sigma(np.zeros((1, 1))) == 1.0
    assert graph.default_sigma(np.zeros((3, 3))) == 1.0
