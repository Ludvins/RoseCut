"""Tests for graph builders, 2D/3D masked grids, cut APIs, sklearn integration, and edge cases."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import rosecut as rc
from scipy import sparse
from scipy.cluster.hierarchy import is_valid_linkage
from sklearn.metrics import adjusted_rand_score


def test_2d_and_3d_masked_grids() -> None:
    rng = np.random.default_rng(101)
    img = rng.normal(0.0, 0.1, size=(16, 16, 2))
    img[:8, :8] += 6.0
    img[8:, 8:] -= 6.0
    mask = np.ones((16, 16), dtype=bool)
    mask[0, 0] = False
    mask[15, 15] = False

    tree = rc.fit_grid(
        img,
        mask=mask,
        connectivity=8,
        model=rc.Gaussian(variance=0.2, prior_variance=20.0),
        standardize=False,
    )
    labels = tree.cut(alpha=1.0)
    assert labels.shape == (16, 16)
    assert labels[0, 0] == -1
    assert labels[15, 15] == -1
    assert np.all(labels[mask] >= 0)
    assert labels[1, 1] == labels[7, 7]
    assert labels[1, 1] != labels[14, 14]

    # 3D volume with 6-connectivity
    vol = rng.normal(0.0, 0.1, size=(6, 6, 6, 1))
    vol[:3] += 5.0
    vol[3:] -= 5.0
    vmask = np.ones((6, 6, 6), dtype=bool)
    vmask[0, 0, 0] = False
    vtree = rc.fit_grid(vol, mask=vmask, connectivity=6, model="nig")
    vlabels = vtree.cut_k(2)
    assert vlabels.shape == (6, 6, 6)
    assert vlabels[0, 0, 0] == -1
    assert np.all(vlabels[:3][vmask[:3]] == vlabels[1, 1, 1])
    assert np.all(vlabels[3:][vmask[3:]] == vlabels[4, 4, 4])
    assert vlabels[1, 1, 1] != vlabels[4, 4, 4]


def test_scipy_sparse_and_radius_graph_inputs() -> None:
    rng = np.random.default_rng(5)
    x = np.vstack([
        rng.normal([0.0, 0.0], 0.2, size=(25, 2)),
        rng.normal([5.0, 5.0], 0.2, size=(25, 2)),
    ])
    truth = np.repeat([0, 1], 25)

    u, v = rc.radius_graph(x, radius=1.2)
    adj = sparse.csr_matrix((np.ones(len(u)), (u, v)), shape=(len(x), len(x)))
    tree = rc.fit(x, edges=adj, model="nig")
    assert adjusted_rand_score(truth, tree.cut_k(2)) == 1.0


def test_cut_k_cut_path_and_scipy_linkage() -> None:
    rng = np.random.default_rng(13)
    centers = [-20.0, -18.0, -12.0, -10.0, 10.0, 12.0, 18.0, 20.0]
    x = np.vstack([rng.normal(loc=c, scale=0.05, size=(8, 2)) for c in centers])
    tree = rc.fit(
        x,
        model=rc.Gaussian(variance=0.05, prior_variance=500.0),
        mode="rosecut",
        threshold=0.5,
        k=40,
        standardize=False,
    )

    for k in (1, 2, 4, 8, 64):
        res = tree.cut_k_with_score(k)
        assert res.n_clusters == k
        assert np.unique(res.labels).size == k

    path = tree.cut_path(n_steps=12)
    assert len(path) == 12
    # Monotonic non-decreasing cluster count as log_alpha increases.
    counts = [row.n_clusters for row in path]
    assert counts == sorted(counts)

    linkage = tree.to_scipy_linkage()
    assert linkage.shape == (len(x) - 1, 4)
    assert is_valid_linkage(linkage)


def test_multithread_determinism() -> None:
    rng = np.random.default_rng(77)
    x = rng.normal(size=(400, 16))
    u, v = rc.knn_graph(x, k=10)

    t1 = rc.fit(x, edges=(u, v), model="nig", mode="rosecut", threshold=0.5, n_jobs=1)
    t4 = rc.fit(x, edges=(u, v), model="nig", mode="rosecut", threshold=0.5, n_jobs=4)
    t8 = rc.fit(x, edges=(u, v), model="nig", mode="rosecut", threshold=0.5, n_jobs=8)

    assert np.array_equal(t1.parents, t4.parents)
    assert np.array_equal(t1.parents, t8.parents)
    assert np.allclose(t1.weights, t8.weights)
    assert np.array_equal(t1.cut(alpha=1.0), t8.cut(alpha=1.0))


def test_sklearn_estimator_and_edge_cases() -> None:
    # Constant feature column should standardize safely without NaN.
    x = np.array([[1.0, 5.0], [1.1, 5.0], [-1.0, 5.0], [-1.1, 5.0]])
    est = rc.RoseCut(model="nig", k=2, n_clusters=2, n_jobs=2)
    labels = est.fit_predict(x)
    assert labels.tolist() in ([0, 0, 1, 1], [1, 1, 0, 0])
    assert est.n_clusters_ == 2
    assert est.cut(alpha=1.0).shape == (4,)
    assert est.cut_k(1).tolist() == [0, 0, 0, 0]

    # Single node and empty-edge disconnected graphs.
    empty_edges = (np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32))
    t_single = rc.fit(np.array([[2.0, 3.0]]), edges=empty_edges, model="gaussian")
    assert t_single.n_leaves == 1
    assert t_single.cut().tolist() == [0]

    # Duplicate edges and self-loops are deduplicated cleanly (4-cell line -> two clusters).
    t_dup = rc.fit(
        np.array([[-2.0], [-2.0], [2.0], [2.0]]),
        edges=(np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 0, 2, 3, 3])),
        model=rc.Gaussian(variance=1.0, prior_variance=144.0),
        standardize=False,
    )
    assert t_dup.cut().tolist() == [0, 0, 1, 1]


def test_validation_errors() -> None:
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        rc.fit(x, alpha=-1.0)
    for invalid_mode in ("invalid", "full", "gated", "two_stage", "greedy"):
        with pytest.raises(ValueError):
            rc.fit(x, mode=invalid_mode)
    with pytest.raises(ValueError):
        rc.fit(x, threshold=1.0)
    with pytest.raises(ValueError):
        rc.fit(np.array([[np.nan, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        rc.fit(np.array([[-1.0, 2.0], [1.0, 2.0]]), model="dirichlet_multinomial")
    with pytest.raises(ValueError):
        rc.fit(np.array([[1.5, 0.0], [0.0, 1.0]]), model="beta_bernoulli")
    with pytest.raises(ValueError):
        rc.fit(x, edges=([0], [5]))


def test_cut_defaults_log_alpha_and_global_greedy_linkage() -> None:
    x = np.array([[-2.0], [-2.0], [2.0], [2.0]])
    edges = (np.array([0, 1, 2], dtype=np.uint32), np.array([1, 2, 3], dtype=np.uint32))
    model = rc.Gaussian(variance=1.0, prior_variance=144.0)

    # Small alpha_build merges all 4 cells; default cut() must use alpha_build rather than 1.0.
    tree_coarse = rc.fit(x, edges=edges, model=model, alpha=1e-4, standardize=False)
    assert tree_coarse.cut().tolist() == [0, 0, 0, 0]
    assert tree_coarse.cut(alpha=1.0).tolist() == [0, 0, 1, 1]

    est = rc.RoseCut(model=model, alpha=1e-4, k=2, standardize=False)
    est.fit(x, edges=edges)
    assert est.cut().tolist() == [0, 0, 0, 0]
    assert est.cut(alpha=1.0).tolist() == [0, 0, 1, 1]

    # log_alpha avoids float64 underflow at extreme scales and validates conflicting inputs.
    res_extreme = tree_coarse.cut_with_score(log_alpha=-5000.0)
    assert res_extreme.n_clusters == 1
    assert res_extreme.log_alpha == -5000.0
    assert res_extreme.alpha == 0.0
    assert tree_coarse.cut(log_alpha=-5000.0).tolist() == [0, 0, 0, 0]

    with pytest.raises(ValueError):
        tree_coarse.cut(alpha=1.0, log_alpha=0.0)
    with pytest.raises(ValueError):
        tree_coarse.cut(log_alpha=float("nan"))

    # Global greedy mode produces strictly increasing merge heights in SciPy linkage.
    greedy_tree = rc.fit(
        x, edges=edges, model=model, mode="global_greedy", threshold=0.0, standardize=False
    )
    linkage = greedy_tree.to_scipy_linkage()
    assert linkage.shape == (3, 4)
    assert is_valid_linkage(linkage)
    assert np.all(np.diff(linkage[:, 2]) > 0)


def test_empty_inputs_and_graph_edge_cases() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        empty_tree = rc.fit(np.empty((0, 3), dtype=np.float64), model="nig")
        assert empty_tree.n_leaves == 0
        assert empty_tree.cut().size == 0

        img = np.zeros((4, 4, 2), dtype=np.float64)
        all_masked = np.zeros((4, 4), dtype=bool)
        masked_tree = rc.fit_grid(img, mask=all_masked, model="nig")
        assert masked_tree.n_leaves == 0
        assert np.all(masked_tree.cut() == -1)

    with pytest.raises(ValueError):
        rc.fit(np.empty((4, 0), dtype=np.float64))
    with pytest.raises(ValueError):
        rc.fit(np.ones((4, 3)), model=rc.Composite([]))
    with pytest.raises(ValueError):
        rc.fit(np.ones((4, 6)), model=rc.Composite([(slice(5, 2), rc.NIG())]))
    with pytest.raises(ValueError):
        rc.fit(np.ones((4, 3)), model=rc.Composite([([0, 0], rc.NIG())]))
    with pytest.raises(ValueError):
        rc.grid_graph((4, 4), connectivity=-1)
    with pytest.raises(ValueError):
        rc.fit_grid(np.zeros((4, 4, 1)), connectivity=300)
    with pytest.raises(ValueError):
        rc.grid_graph((2, 2, 2), connectivity=4)
    with pytest.raises(ValueError):
        rc.fit(np.zeros((4, 4, 2)), edges=([0], [1]))

    # Explicit zero entries in sparse matrices/arrays should not emit edges.
    mat = sparse.csr_matrix(([1.0, 0.0], ([0, 1], [1, 2])), shape=(3, 3))
    u_sp, v_sp = rc.as_edge_list(mat, 3)
    assert list(zip(u_sp.tolist(), v_sp.tolist(), strict=True)) == [(0, 1)]
    arr_sp = sparse.csr_array(([1.0, 0.0], ([0, 1], [1, 2])), shape=(3, 3))
    u_arr, v_arr = rc.as_edge_list(arr_sp, 3)
    assert list(zip(u_arr.tolist(), v_arr.tolist(), strict=True)) == [(0, 1)]

    # Exact duplicate points in knn_graph still preserve k distinct neighbors per vertex.
    dup_x = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.1, 0.0], [2.0, 0.0]])
    u_union, v_union = rc.knn_graph(dup_x, k=2, mode="union")
    deg = np.bincount(np.concatenate([u_union, v_union]), minlength=len(dup_x))
    assert np.all(deg >= 2)

    # Mutual mode emits canonical u < v edges without symmetric duplicates.
    u_mut, v_mut = rc.knn_graph(dup_x, k=2, mode="mutual")
    assert np.all(u_mut < v_mut)
    assert len(set(zip(u_mut.tolist(), v_mut.tolist(), strict=True))) == len(u_mut)
