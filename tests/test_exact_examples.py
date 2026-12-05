"""Tests verifying exact numerical agreement on worked small-graph BHC examples."""

from __future__ import annotations

import numpy as np
import rosecut as rc
from sklearn.metrics import adjusted_rand_score


def _chain_edges(n: int) -> tuple[np.ndarray, np.ndarray]:
    u = np.arange(n - 1, dtype=np.uint32)
    v = np.arange(1, n, dtype=np.uint32)
    return u, v


def test_three_cell_example() -> None:
    x = np.array([[-2.0], [-2.0], [2.0]])
    model = rc.Gaussian(variance=1.0, prior_variance=144.0)
    for mode, threshold in (("rosecut", 0.5), ("global_greedy", None)):
        tree = rc.fit(
            x,
            edges=_chain_edges(3),
            model=model,
            mode=mode,
            threshold=threshold,
            standardize=False,
        )
        labels = tree.cut(alpha=1.0)
        assert labels.tolist() == [0, 0, 1]
    # Unconditional t=0 (`rosecut` default) links C->B in round 1 -> {A, B, C}; the cut opens it.
    uncond_tree = rc.fit(x, edges=_chain_edges(3), model=model, mode="rosecut", standardize=False)
    assert uncond_tree.cut(alpha=1.0).tolist() == [0, 1, 2]


def test_four_cell_example() -> None:
    x = np.array([[-2.0], [-2.0], [2.0], [2.0]])
    model = rc.Gaussian(variance=1.0, prior_variance=144.0)
    for mode, threshold in (("rosecut", 0.0), ("rosecut", 0.5), ("global_greedy", 0.5)):
        tree = rc.fit(
            x,
            edges=_chain_edges(4),
            model=model,
            mode=mode,
            threshold=threshold,
            standardize=False,
        )
        labels = tree.cut(alpha=1.0)
        assert labels.tolist() == [0, 0, 1, 1]
    # Coarsening cut on rosecut (t=0 or t=0.5) and threshold=0 global_greedy reaches 1 cluster.
    for threshold in (0.0, 0.5):
        tree = rc.fit(
            x,
            edges=_chain_edges(4),
            model=model,
            mode="rosecut",
            threshold=threshold,
            standardize=False,
        )
        assert tree.cut_k(1).tolist() == [0, 0, 0, 0]
    greedy_full = rc.fit(
        x,
        edges=_chain_edges(4),
        model=model,
        mode="global_greedy",
        threshold=0.0,
        standardize=False,
    )
    assert greedy_full.cut_k(1).tolist() == [0, 0, 0, 0]


def test_eleven_cell_walkthrough() -> None:
    x = np.array(
        [[-2.0], [-2.0], [2.0], [-4.0], [-4.0], [-6.0], [-6.0], [2.0], [2.0], [4.0], [4.0]]
    )
    model = rc.Gaussian(variance=1.0, prior_variance=144.0)
    tree = rc.fit(x, edges=_chain_edges(11), model=model, mode="rosecut", standardize=False)
    labels = tree.cut(alpha=1.0)
    # A | B | C | DE | FG | HIJK
    assert labels.tolist() == [0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5]


def test_sixteen_cell_presets_and_counterexample() -> None:
    model = rc.Gaussian(variance=1.0, prior_variance=144.0)
    edges = _chain_edges(16)

    # 1. Equal regions · agreement
    x_eq = np.array([[c + o] for c in (-6.0, -2.0, 2.0, 6.0) for o in (-0.2, -0.2, 0.2, 0.2)])
    truth_eq = np.repeat(np.arange(4), 4)
    tree_eq = rc.fit(x_eq, edges=edges, model=model, mode="rosecut", standardize=False)
    assert adjusted_rand_score(truth_eq, tree_eq.cut(alpha=1.0)) == 1.0
    assert adjusted_rand_score(np.repeat(np.arange(2), 8), tree_eq.cut(alpha=np.exp(-12.0))) == 1.0
    assert tree_eq.cut(alpha=np.exp(-128.0)).tolist() == [0] * 16

    # 2. Unequal regions · agreement
    x_uneq = np.array(
        [[-6.1], [-6.0], [-5.9], [-2.2], [-2.1], [-2.0], [-1.9], [1.9],
         [2.1], [5.7], [5.8], [5.9], [6.0], [6.1], [6.2], [6.3]]
    )
    truth_uneq = np.repeat(np.arange(4), [3, 4, 2, 7])
    for mode, threshold in (("rosecut", 0.0), ("rosecut", 0.5), ("global_greedy", 0.5)):
        tree = rc.fit(
            x_uneq, edges=edges, model=model, mode=mode, threshold=threshold, standardize=False
        )
        assert adjusted_rand_score(truth_uneq, tree.cut(alpha=1.0)) == 1.0

    # 3. Unequal regions · counterexample where unconditional t=0 splits D-H into 5 regions,
    #    whereas threshold=0.5 rosecut and global_greedy recover all 4 planted regions cleanly.
    x_diff = np.array(
        [[-6.2], [-5.9], [-6.0], [-2.2], [-2.0], [-1.8], [-2.1], [-1.9],
         [1.8], [2.1], [5.8], [6.0], [6.2], [5.9], [6.1], [6.0]]
    )
    truth_diff = np.repeat(np.arange(4), [3, 5, 2, 6])

    uncond_tree = rc.fit(x_diff, edges=edges, model=model, mode="rosecut", standardize=False)
    uncond_labels = uncond_tree.cut(alpha=1.0)
    assert np.unique(uncond_labels).size == 5
    assert np.isclose(adjusted_rand_score(truth_diff, uncond_labels), 0.853241, atol=1e-4)

    for mode, threshold in (("rosecut", 0.5), ("global_greedy", None)):
        t = rc.fit(
            x_diff, edges=edges, model=model, mode=mode, threshold=threshold, standardize=False
        )
        assert adjusted_rand_score(truth_diff, t.cut(alpha=1.0)) == 1.0

    # With threshold=0.5, rosecut still continues to a single root so coarse cuts remain available.
    warm_tree = rc.fit(
        x_diff, edges=edges, model=model, mode="rosecut", threshold=0.5, standardize=False
    )
    assert warm_tree.n_roots == 1
    assert np.unique(warm_tree.cut_k(1)).size == 1
