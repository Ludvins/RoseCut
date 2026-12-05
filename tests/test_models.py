"""Tests for all five conjugate likelihood models on synthetic recovery benchmarks."""

from __future__ import annotations

import numpy as np
import rosecut as rc
from sklearn.metrics import adjusted_rand_score


def test_gaussian_isotropic_recovery() -> None:
    rng = np.random.default_rng(42)
    centers = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0], [8.0, 8.0]])
    x = np.vstack([c + rng.normal(scale=0.35, size=(40, 2)) for c in centers])
    truth = np.repeat(np.arange(4), 40)

    tree = rc.fit(x, model=rc.Gaussian(variance=0.2, prior_variance=50.0), k=12, standardize=False)
    pred = tree.cut(alpha=1.0)
    assert adjusted_rand_score(truth, pred) > 0.98


def test_nig_heteroscedastic_clusters() -> None:
    rng = np.random.default_rng(7)
    # Cluster 0: tight; Cluster 1: wide spread; Cluster 2: shifted mean & moderate spread.
    c0 = rng.normal(loc=[-6.0, -6.0], scale=0.1, size=(60, 2))
    c1 = rng.normal(loc=[6.0, -6.0], scale=1.2, size=(60, 2))
    c2 = rng.normal(loc=[0.0, 6.0], scale=0.4, size=(60, 2))
    x = np.vstack([c0, c1, c2])
    truth = np.repeat(np.arange(3), 60)

    tree = rc.fit(x, model="nig", k=12)
    pred = tree.cut_k(3)
    assert adjusted_rand_score(truth, pred) > 0.95
    # Default cut(alpha=1.0) should also yield clean high-ARI clusters.
    assert adjusted_rand_score(truth, tree.cut(alpha=1.0)) > 0.85


def test_dirichlet_multinomial_count_profiles() -> None:
    rng = np.random.default_rng(11)
    p0 = rng.multinomial(60, [0.75, 0.15, 0.05, 0.05], size=45)
    p1 = rng.multinomial(60, [0.05, 0.05, 0.75, 0.15], size=45)
    p2 = rng.multinomial(60, [0.10, 0.70, 0.10, 0.10], size=45)
    x = np.vstack([p0, p1, p2]).astype(np.float64)
    truth = np.repeat(np.arange(3), 45)

    tree = rc.fit(x, model=rc.DirichletMultinomial(concentration=0.5), k=12)
    assert adjusted_rand_score(truth, tree.cut(alpha=1.0)) > 0.95


def test_beta_bernoulli_binary_profiles() -> None:
    rng = np.random.default_rng(19)
    b0 = rng.binomial(1, [0.9] * 4 + [0.1] * 8, size=(50, 12))
    b1 = rng.binomial(1, [0.1] * 4 + [0.9] * 4 + [0.1] * 4, size=(50, 12))
    b2 = rng.binomial(1, [0.1] * 8 + [0.9] * 4, size=(50, 12))
    x = np.vstack([b0, b1, b2]).astype(np.float64)
    truth = np.repeat(np.arange(3), 50)

    tree = rc.fit(x, model=rc.BetaBernoulli(a0=0.5, b0=0.5), k=12)
    assert adjusted_rand_score(truth, tree.cut(alpha=1.0)) > 0.90


def test_composite_mixed_type_table() -> None:
    rng = np.random.default_rng(23)
    # 3 clusters combining 2 continuous features + 3 multinomial counts + 2 binary flags.
    n = 40
    cont = np.vstack([
        rng.normal([-4.0, -4.0], 0.3, size=(n, 2)),
        rng.normal([0.0, 4.0], 0.3, size=(n, 2)),
        rng.normal([4.0, -4.0], 0.3, size=(n, 2)),
    ])
    counts = np.vstack([
        rng.multinomial(30, [0.8, 0.1, 0.1], size=n),
        rng.multinomial(30, [0.1, 0.8, 0.1], size=n),
        rng.multinomial(30, [0.1, 0.1, 0.8], size=n),
    ]).astype(np.float64)
    binary = np.vstack([
        rng.binomial(1, [0.9, 0.1], size=(n, 2)),
        rng.binomial(1, [0.1, 0.9], size=(n, 2)),
        rng.binomial(1, [0.9, 0.9], size=(n, 2)),
    ]).astype(np.float64)
    x = np.hstack([cont, counts, binary])
    truth = np.repeat(np.arange(3), n)

    composite = rc.Composite([
        (slice(0, 2), rc.NIG()),
        ((2, 5), rc.DirichletMultinomial(concentration=0.5)),
        ([5, 6], rc.BetaBernoulli(a0=0.5, b0=0.5)),
    ])
    tree = rc.fit(x, model=composite, k=12)
    assert adjusted_rand_score(truth, tree.cut_k(3)) > 0.98


def test_global_greedy_mode_supports_all_models() -> None:
    rng = np.random.default_rng(31)
    x_cont = np.vstack([rng.normal(loc=4.0 * i, scale=0.2, size=(20, 2)) for i in range(3)])
    truth = np.repeat(np.arange(3), 20)
    for model in ("nig", rc.Gaussian(variance=0.1, prior_variance=50.0)):
        t = rc.fit(
            x_cont, model=model, mode="global_greedy", k=12, standardize=(model == "nig")
        )
        assert adjusted_rand_score(truth, t.cut(alpha=1.0)) > 0.95

    x_cnt = np.vstack([
        rng.multinomial(40, [0.8, 0.1, 0.1], size=20),
        rng.multinomial(40, [0.1, 0.8, 0.1], size=20),
        rng.multinomial(40, [0.1, 0.1, 0.8], size=20),
    ]).astype(np.float64)
    t_dm = rc.fit(x_cnt, model=rc.DirichletMultinomial(0.5), mode="global_greedy", k=12)
    assert adjusted_rand_score(truth, t_dm.cut(alpha=1.0)) > 0.95

    x_bin = np.vstack([
        rng.binomial(1, [0.9] * 4 + [0.1] * 8, size=(20, 12)),
        rng.binomial(1, [0.1] * 4 + [0.9] * 4 + [0.1] * 4, size=(20, 12)),
        rng.binomial(1, [0.1] * 8 + [0.9] * 4, size=(20, 12)),
    ]).astype(np.float64)
    t_bb = rc.fit(x_bin, model=rc.BetaBernoulli(0.5, 0.5), mode="global_greedy", k=12)
    assert adjusted_rand_score(truth, t_bb.cut(alpha=1.0)) > 0.90

    comp = rc.Composite([(slice(0, 2), rc.NIG()), ((2, 5), rc.DirichletMultinomial(0.5))])
    t_comp = rc.fit(np.hstack([x_cont, x_cnt]), model=comp, mode="global_greedy", k=12)
    assert adjusted_rand_score(truth, t_comp.cut(alpha=1.0)) > 0.95


def test_composite_honors_standardize_false() -> None:
    # Two clusters separated only in feature variance after an unscaled offset of 1000x.
    rng = np.random.default_rng(123)
    x0 = np.column_stack([rng.normal(0.0, 0.2, 30), rng.normal(0.0, 0.2, 30)])
    x1 = np.column_stack([rng.normal(1000.0, 0.2, 30), rng.normal(0.0, 0.2, 30)])
    x = np.vstack([x0, x1])
    x_scaled_input = x.copy()
    x_scaled_input[:, 0] *= 100.0  # huge raw spread; Gaussian(sigma^2=1, tau^2=1) distinguishes it

    comp = rc.Composite([((0, 2), rc.Gaussian())])
    t_raw = rc.fit(x_scaled_input, model=comp, standardize=False, k=8)
    t_auto = rc.fit(x_scaled_input, model=comp, standardize="auto", k=8)

    # Without standardization, raw scale != z-scored scale so leaf marginal weights differ.
    n = len(x_scaled_input)
    assert not np.allclose(t_raw.weights[:n], t_auto.weights[:n])


def test_exact_log_score_model_selection() -> None:
    rng = np.random.default_rng(7)
    # 1. Heteroscedastic 3-cluster data: NIG adapts per-cluster variance -> higher log_score
    #    than a single mis-specified isotropic Gaussian(variance=1.0).
    x_het = np.vstack([
        rng.normal(loc=[-6.0, -6.0], scale=0.1, size=(60, 2)),
        rng.normal(loc=[6.0, -6.0], scale=1.2, size=(60, 2)),
        rng.normal(loc=[0.0, 6.0], scale=0.4, size=(60, 2)),
    ])
    t_nig = rc.fit(x_het, model="nig", mode="rosecut", threshold=0.5, k=12)
    t_gau = rc.fit(x_het, model=rc.Gaussian(variance=1.0, prior_variance=1.0), k=12)
    assert t_nig.cut_with_score().log_score > t_gau.cut_with_score().log_score

    # 2. Isotropic Gaussian clusters (sigma^2 = 0.2): true variance maximizes exact log_score.
    centers = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0], [8.0, 8.0]])
    x_iso = np.vstack([c + rng.normal(scale=np.sqrt(0.2), size=(40, 2)) for c in centers])
    scores = {
        var: rc.fit(
            x_iso,
            model=rc.Gaussian(variance=var, prior_variance=50.0),
            k=12,
            standardize=False,
        )
        .cut_with_score(alpha=1.0)
        .log_score
        for var in (0.01, 0.2, 5.0)
    }
    assert scores[0.2] > scores[0.01]
    assert scores[0.2] > scores[5.0]

    # 3. Exact log_score agrees between rosecut and global_greedy when partitions match.
    x_line = np.array([[-2.0], [-2.0], [2.0], [2.0]])
    edges = (np.array([0, 1, 2], dtype=np.uint32), np.array([1, 2, 3], dtype=np.uint32))
    m = rc.Gaussian(variance=1.0, prior_variance=144.0)
    r1 = rc.fit(x_line, edges=edges, model=m, mode="rosecut", standardize=False).cut_with_score()
    r2 = rc.fit(
        x_line, edges=edges, model=m, mode="global_greedy", standardize=False
    ).cut_with_score()
    assert r1.labels.tolist() == r2.labels.tolist() == [0, 0, 1, 1]
    assert np.isclose(r1.log_score, r2.log_score, atol=1e-12)
