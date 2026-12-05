"""Generates compact precomputed RoseCut hierarchies for the GitHub Pages showcase."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import rosecut as rc
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"


def _b64(arr: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=dtype).tobytes()).decode("ascii")


def _serialize_tree(tree: rc.Hierarchy, *, binary: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_leaves": int(tree.n_leaves),
        "n_nodes": int(tree.n_nodes),
        "n_roots": int(tree.n_roots),
        "alpha_build": float(tree.alpha_build),
        "log_leaf_const": float(tree.log_leaf_const),
        "n_rounds": int(tree.n_rounds),
        "stage1_rounds": int(tree.stage1_rounds),
        "edges_scored": int(tree.edges_scored),
        "parents_built": int(tree.parents_built),
        "levels": [[int(s), int(e)] for s, e in tree.levels],
    }
    if binary:
        out["parents_b64"] = _b64(tree.parents, "<i4")
        out["weights_b64"] = _b64(np.round(tree.weights, 7), "<f8")
    else:
        out["parents"] = tree.parents.tolist()
        out["weights"] = [round(float(w), 6) for w in tree.weights.tolist()]
    return out


def _majority_purity(regions: np.ndarray, reference: np.ndarray) -> float:
    valid = (regions >= 0) & (reference >= 0)
    reg = regions[valid].astype(np.int64)
    ref = reference[valid].astype(np.int64)
    classes = int(ref.max()) + 1
    pairs, counts = np.unique(reg * classes + ref, return_counts=True)
    best = np.zeros(int(reg.max()) + 1, dtype=np.int64)
    np.maximum.at(best, pairs // classes, counts)
    return float(100.0 * best.sum() / valid.sum())


def _chain_edges(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.arange(n - 1, dtype=np.uint32), np.arange(1, n, dtype=np.uint32)


def _stretch_rgb(channels: np.ndarray) -> np.ndarray:
    h, w, c = channels.shape
    assert c >= 3
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for idx in range(3):
        band = channels[..., idx]
        lo, hi = np.percentile(band, [2.0, 98.0])
        span = max(float(hi - lo), 1e-6)
        norm = np.clip((band - lo) / span, 0.0, 1.0)
        rgb[..., idx] = np.round(norm * 255.0).astype(np.uint8)
    return rgb


def build_contraction_presets() -> dict[str, Any]:
    model = rc.Gaussian(variance=1.0, prior_variance=144.0)
    presets_spec = [
        (
            "sixteen_counterexample",
            "16-Cell Unequal (Counterexample)",
            "Unequal blocks [3, 5, 2, 6]: unconditional RoseCut (t = 0) chains weak boundary "
            "links into 5 clusters at alpha = 1, while raising Threshold t = 0.50 or using "
            "Global Greedy recovers all 4 planted clusters.",
            [
                -6.2,
                -5.9,
                -6.0,
                -2.2,
                -2.0,
                -1.8,
                -2.1,
                -1.9,
                1.8,
                2.1,
                5.8,
                6.0,
                6.2,
                5.9,
                6.1,
                6.0,
            ],
            [0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3],
        ),
        (
            "eleven_cell",
            "11-Cell Mixed Line",
            "Worked 11-cell chain mixing singletons and tight pairs: RoseCut (t = 0) builds the "
            "rose tree in 3 parallel rounds while the cut yields 6 regions.",
            [-2.0, -2.0, 2.0, -4.0, -4.0, -6.0, -6.0, 2.0, 2.0, 4.0, 4.0],
            [0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5],
        ),
        (
            "sixteen_equal",
            "16-Cell Balanced Regions",
            "Four symmetric 4-cell blocks separated along a 1D chain: RoseCut (t = 0) agrees "
            "with Global Greedy BHC across alpha = 1, alpha = exp(-12), and alpha = exp(-128).",
            [c + o for c in (-6.0, -2.0, 2.0, 6.0) for o in (-0.2, -0.2, 0.2, 0.2)],
            [i // 4 for i in range(16)],
        ),
        (
            "four_cell",
            "4-Cell Line",
            "Minimal 4-cell line [-2, -2, +2, +2]: contracts into {A,B} and {C,D} in Round 1 and "
            "joins both pairs at the root in Round 2.",
            [-2.0, -2.0, 2.0, 2.0],
            [0, 0, 1, 1],
        ),
    ]

    presets: dict[str, Any] = {}
    for key, title, description, values, truth in presets_spec:
        x = np.asarray(values, dtype=np.float64)[:, np.newaxis]
        edges = _chain_edges(len(values))
        labels = [chr(ord("A") + i) for i in range(len(values))]
        modes: dict[str, Any] = {}
        for mode in ("rosecut", "global_greedy"):
            tree = rc.fit(x, edges=edges, model=model, mode=mode, standardize=False)
            modes[mode] = _serialize_tree(tree, binary=False)
        presets[key] = {
            "title": title,
            "description": description,
            "values": values,
            "labels": labels,
            "truth": truth,
            "modes": modes,
        }
    return presets


def build_tabular_example() -> dict[str, Any]:
    rng = np.random.default_rng(7)
    # Four distinct spreads grouped into Left pair (tight + medium) and Right pair (wide + medium).
    c0 = rng.normal(loc=[-3.6, -1.6], scale=0.14, size=(60, 2))
    c1 = rng.normal(loc=[-2.6, 1.6], scale=0.36, size=(60, 2))
    c2 = rng.normal(loc=[3.2, -1.3], scale=1.05, size=(60, 2))
    c3 = rng.normal(loc=[3.4, 2.1], scale=0.36, size=(60, 2))
    x = np.vstack([c0, c1, c2, c3])
    truth = np.repeat(np.arange(4), 60)

    k = 12
    u, v = rc.knn_graph(x, k=k, mode="union")
    # Connect separate k-NN islands with shortest cross-component bridges so the tree has 1 root.
    adj = sparse.csr_matrix((np.ones(len(u)), (u, v)), shape=(len(x), len(x)))
    n_comp, comp = connected_components(adj, directed=False)
    extra_u: list[int] = []
    extra_v: list[int] = []
    while n_comp > 1:
        idx0 = np.flatnonzero(comp == 0)
        idx_rest = np.flatnonzero(comp != 0)
        d2 = np.sum((x[idx0][:, None, :] - x[idx_rest][None, :, :]) ** 2, axis=2)
        i_min, j_min = np.unravel_index(int(np.argmin(d2)), d2.shape)
        a, b = int(idx0[i_min]), int(idx_rest[j_min])
        extra_u.append(a)
        extra_v.append(b)
        comp[comp == comp[b]] = 0
        n_comp -= 1
    if extra_u:
        u = np.concatenate([u, np.asarray(extra_u, dtype=np.uint32)])
        v = np.concatenate([v, np.asarray(extra_v, dtype=np.uint32)])

    g_var, g_pvar = 0.08, 15.0
    tree_nig = rc.fit(
        x, edges=(u, v), model="nig", mode="rosecut", threshold=0.5, standardize="auto"
    )
    tree_gauss = rc.fit(
        x,
        edges=(u, v),
        model=rc.Gaussian(variance=g_var, prior_variance=g_pvar),
        mode="rosecut",
        threshold=0.5,
        standardize=False,
    )

    c_nig = tree_nig.cut_with_score(alpha=1.0)
    c_gau = tree_gauss.cut_with_score(alpha=1.0)
    ari_nig = adjusted_rand_score(truth, c_nig.labels)
    ari_gau = adjusted_rand_score(truth, c_gau.labels)
    assert tree_nig.n_roots == 1, f"expected 1 NIG root, got {tree_nig.n_roots}"
    assert tree_gauss.n_roots == 1, f"expected 1 Gauss root, got {tree_gauss.n_roots}"
    assert c_nig.n_clusters == 4 and ari_nig >= 0.99, (
        f"unexpected NIG cut at alpha=1: k={c_nig.n_clusters}, ARI={ari_nig:.3f}"
    )
    assert tree_nig.cut_k_with_score(2).n_clusters == 2
    assert c_gau.n_clusters >= 10 and ari_gau < 0.88, (
        f"expected Gaussian oversplitting at alpha=1: k={c_gau.n_clusters}, ARI={ari_gau:.3f}"
    )
    return {
        "n_samples": int(len(x)),
        "k": k,
        "default_mode": "rosecut",
        "default_threshold": 0.5,
        "points": np.round(x, 3).tolist(),
        "edges": {"u": u.tolist(), "v": v.tolist()},
        "truth": truth.tolist(),
        "gaussian_defaults": {"variance": g_var, "prior_variance": g_pvar},
        "models": {
            "nig": {
                "title": "NIG (Heteroscedastic)",
                "tree": _serialize_tree(tree_nig, binary=False),
            },
            "gaussian": {
                "title": "Gaussian (Isotropic)",
                "tree": _serialize_tree(tree_gauss, binary=False),
            },
        },
    }


def build_spatial_synthetic() -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    ny = (yy - h * 0.5) / (h * 0.5)
    nx = (xx - w * 0.5) / (w * 0.5)

    # Irregular ocean/lake mask plus rounded outer corners to exercise fit_grid(mask=...).
    lake = ((nx - 0.12) ** 2 / 0.14 + (ny + 0.08) ** 2 / 0.09) < 0.38
    fjord = (np.abs(nx - 0.35 - 0.12 * np.sin(ny * 4.5)) < 0.07) & (ny > 0.0)
    corner_cut = (nx**2 + ny**2) > 1.38
    mask = ~(lake | fjord | corner_cut)

    # Five organically shaped land-cover regions with 3 smooth channels + noise.
    reg = np.zeros((h, w), dtype=np.int32)
    reg[(ny < -0.15 + 0.14 * np.sin(nx * 3.5)) & (nx < 0.05 + 0.1 * np.cos(ny * 3.0))] = 0
    reg[(ny < -0.1 + 0.12 * np.cos(nx * 3.2)) & (nx >= 0.05 + 0.1 * np.cos(ny * 3.0))] = 1
    reg[(ny >= -0.15 + 0.14 * np.sin(nx * 3.5)) & (nx < -0.15 + 0.12 * np.sin(ny * 4.0))] = 2
    reg[(ny >= -0.1 + 0.12 * np.cos(nx * 3.2)) & (nx >= -0.15 + 0.12 * np.sin(ny * 4.0))] = 3
    reg[(nx > 0.25) & (ny > 0.22 + 0.1 * np.sin(nx * 5.0))] = 4

    centroids = np.array(
        [
            [-2.2, 1.8, -0.8],
            [2.0, 1.9, -1.6],
            [-1.7, -2.0, 1.5],
            [1.9, -1.6, 2.2],
            [0.2, 2.6, 2.5],
        ]
    )
    img = centroids[reg] + 0.22 * np.stack(
        [np.sin(nx * 3.1), np.cos(ny * 2.9), np.sin((nx + ny) * 2.4)],
        axis=-1,
    )
    img += rng.normal(0.0, 0.22, size=(h, w, 3))
    rgb = _stretch_rgb(img)
    rgb[~mask] = np.array([232, 238, 235], dtype=np.uint8)

    model = rc.Gaussian(variance=0.18, prior_variance=8.0)
    trees: dict[str, Any] = {}
    index_map_bytes: str | None = None
    for key, mode, threshold in (
        ("rosecut", "rosecut", 0.0),
        ("rosecut_t05", "rosecut", 0.5),
        ("global_greedy", "global_greedy", 0.5),
    ):
        tree = rc.fit_grid(
            img,
            mask=mask,
            connectivity=8,
            model=model,
            mode=mode,
            threshold=threshold,
            standardize=False,
        )
        trees[key] = _serialize_tree(tree, binary=True)
        if index_map_bytes is None and tree._index_map is not None:  # noqa: SLF001
            index_map_bytes = _b64(tree._index_map, "<i4")  # noqa: SLF001

    assert index_map_bytes is not None
    return {
        "shape": [h, w],
        "n_valid": int(mask.sum()),
        "n_masked": int((~mask).sum()),
        "rgb_b64": _b64(rgb, "u1"),
        "mask_b64": _b64(mask.astype(np.uint8), "u1"),
        "index_map_b64": index_map_bytes,
        "modes": trees,
    }


def build_gallery() -> dict[str, Any]:
    rng = np.random.default_rng(42)

    # 1. NIG heteroscedastic scatter
    x_nig = np.vstack(
        [
            rng.normal([-3.5, -2.5], 0.15, size=(40, 2)),
            rng.normal([3.5, -1.5], 1.05, size=(40, 2)),
            rng.normal([0.0, 3.2], 0.38, size=(40, 2)),
        ]
    )
    lab_nig = rc.fit(x_nig, model="nig", k=12).cut_k(3)

    # 2. Gaussian isotropic scatter
    x_gau = np.vstack(
        [rng.normal(c, 0.35, size=(30, 2)) for c in ([0, 0], [5, 0], [0, 5], [5, 5])]
    )
    lab_gau = rc.fit(
        x_gau, model=rc.Gaussian(variance=0.2, prior_variance=40.0), k=10, standardize=False
    ).cut(alpha=1.0)

    # 3. Dirichlet-Multinomial topic counts
    x_dm = np.vstack(
        [
            rng.multinomial(50, [0.75, 0.15, 0.05, 0.05], size=15),
            rng.multinomial(50, [0.05, 0.05, 0.75, 0.15], size=15),
            rng.multinomial(50, [0.10, 0.70, 0.10, 0.10], size=15),
        ]
    ).astype(np.float64)
    lab_dm = rc.fit(x_dm, model=rc.DirichletMultinomial(0.5), k=10).cut(alpha=1.0)
    order_dm = np.argsort(lab_dm, kind="stable")

    # 4. Beta-Bernoulli binary profiles
    x_bb = np.vstack(
        [
            rng.binomial(1, [0.92] * 4 + [0.08] * 8, size=(15, 12)),
            rng.binomial(1, [0.08] * 4 + [0.92] * 4 + [0.08] * 4, size=(15, 12)),
            rng.binomial(1, [0.08] * 8 + [0.92] * 4, size=(15, 12)),
        ]
    ).astype(np.float64)
    lab_bb = rc.fit(x_bb, model=rc.BetaBernoulli(0.5, 0.5), k=10).cut(alpha=1.0)
    order_bb = np.argsort(lab_bb, kind="stable")

    # 5. Composite mixed table (2 continuous + 3 counts + 2 binary)
    cont = np.vstack(
        [
            rng.normal([-3.5, -3.5], 0.3, size=(15, 2)),
            rng.normal([0.0, 3.5], 0.3, size=(15, 2)),
            rng.normal([3.5, -3.5], 0.3, size=(15, 2)),
        ]
    )
    cnts = np.vstack(
        [
            rng.multinomial(30, [0.8, 0.1, 0.1], size=15),
            rng.multinomial(30, [0.1, 0.8, 0.1], size=15),
            rng.multinomial(30, [0.1, 0.1, 0.8], size=15),
        ]
    ).astype(np.float64)
    bits = np.vstack(
        [
            rng.binomial(1, [0.9, 0.1], size=(15, 2)),
            rng.binomial(1, [0.1, 0.9], size=(15, 2)),
            rng.binomial(1, [0.9, 0.9], size=(15, 2)),
        ]
    ).astype(np.float64)
    x_comp = np.hstack([cont, cnts, bits])
    comp_model = rc.Composite(
        [
            (slice(0, 2), rc.NIG()),
            ((2, 5), rc.DirichletMultinomial(0.5)),
            ([5, 6], rc.BetaBernoulli(0.5, 0.5)),
        ]
    )
    lab_comp = rc.fit(x_comp, model=comp_model, k=10).cut_k(3)
    order_comp = np.argsort(lab_comp, kind="stable")

    return {
        "nig": {
            "points": np.round(x_nig, 3).tolist(),
            "labels": lab_nig.tolist(),
        },
        "gaussian": {
            "points": np.round(x_gau, 3).tolist(),
            "labels": lab_gau.tolist(),
        },
        "dirichlet_multinomial": {
            "counts": x_dm[order_dm].astype(int).tolist(),
            "labels": lab_dm[order_dm].tolist(),
        },
        "beta_bernoulli": {
            "bits": x_bb[order_bb].astype(int).tolist(),
            "labels": lab_bb[order_bb].tolist(),
        },
        "composite": {
            "cont": np.round(cont[order_comp], 2).tolist(),
            "counts": cnts[order_comp].astype(int).tolist(),
            "bits": bits[order_comp].astype(int).tolist(),
            "labels": lab_comp[order_comp].tolist(),
        },
    }


def build_benchmarks() -> dict[str, Any]:
    return {
        "tabular": [
            {
                "label": "10k NIG",
                "global_greedy_s": 0.7659,
                "rosecut_1t_s": 0.0287,
                "rosecut_8t_s": 0.0101,
            },
            {
                "label": "10k Gauss",
                "global_greedy_s": 0.3471,
                "rosecut_1t_s": 0.0115,
                "rosecut_8t_s": 0.0077,
            },
            {
                "label": "50k NIG",
                "global_greedy_s": 27.7370,
                "rosecut_1t_s": 0.1668,
                "rosecut_8t_s": 0.0466,
            },
            {
                "label": "50k Gauss",
                "global_greedy_s": 13.6259,
                "rosecut_1t_s": 0.0587,
                "rosecut_8t_s": 0.0263,
            },
        ],
        "denmark_128": [
            {"label": "Python/NumPy Global Greedy", "ms": 5844.0, "regions": 61, "purity": 54.4},
            {"label": "Python/NumPy (4 procs)", "ms": 1275.0, "regions": 235, "purity": 81.5},
            {"label": "Rust Global Greedy (1t)", "ms": 279.03, "regions": 61, "purity": 54.43},
            {"label": "RoseCut t=0 (1t)", "ms": 11.74, "regions": 235, "purity": 81.46},
            {"label": "RoseCut t=0 (8t)", "ms": 8.10, "regions": 235, "purity": 81.46},
            {"label": "RoseCut t=0.5 (8t)", "ms": 7.99, "regions": 200, "purity": 79.03},
        ],
        "jutland_2m": [
            {"label": "Python/NumPy (1 proc)", "s": 5.088, "startup_s": 0.000, "units": 13478},
            {"label": "Python/NumPy (16 procs)", "s": 2.848, "startup_s": 1.929, "units": 13478},
            {"label": "RoseCut t=0 (1t)", "s": 1.589, "startup_s": 0.0, "units": 13478},
            {"label": "RoseCut t=0 (4t)", "s": 1.078, "startup_s": 0.0, "units": 13478},
            {"label": "RoseCut t=0 (8t)", "s": 1.037, "startup_s": 0.0, "units": 13478},
            {"label": "RoseCut t=0.5 (8t)", "s": 1.047, "startup_s": 0.0, "units": 11152},
        ],
    }


def build_denmark_128(denmark_npz: Path | None) -> dict[str, Any] | None:
    if denmark_npz is None or not denmark_npz.exists():
        print("Skipping denmark_128.json (pass --denmark-npz or set ROSECUT_DENMARK_NPZ)")
        return None

    side = 128
    with np.load(denmark_npz, allow_pickle=False) as data:
        raster = data["encoded"]
        row, col = ((length - side) // 2 for length in raster.shape[:2])
        crop = raster[row : row + side, col : col + side]
        field_id = data["field_id"][row : row + side, col : col + side].astype(np.int32)

    flat = crop.reshape(-1, crop.shape[-1]).astype(np.float64)
    decoded = np.sign(flat) * (flat / 127.5) ** 2
    mean = decoded.mean(axis=0)
    std = decoded.std(axis=0)
    std = np.where(std <= 1e-12, 1.0, std)
    features = np.ascontiguousarray((decoded - mean) / std, dtype=np.float64).reshape(crop.shape)

    # Top-3 PCA components of standardized 64-D embeddings -> crisp false-color RGB base image.
    _, _, vt = np.linalg.svd(features.reshape(-1, 64), full_matrices=False)
    pca3 = (features.reshape(-1, 64) @ vt[:3].T).reshape(side, side, 3)
    rgb = _stretch_rgb(pca3)

    # Remap valid non-negative field IDs cleanly into uint16 (65535 = masked/unlabeled).
    compact_field = np.full((side, side), 65535, dtype=np.uint16)
    valid_mask = field_id >= 0
    _, inverse = np.unique(field_id[valid_mask], return_inverse=True)
    compact_field[valid_mask] = inverse.astype(np.uint16)

    model = rc.Gaussian(variance=1.0, prior_variance=1.0)
    trees: dict[str, Any] = {}
    for key, mode, threshold in (
        ("rosecut", "rosecut", 0.0),
        ("rosecut_t05", "rosecut", 0.5),
        ("global_greedy", "global_greedy", 0.5),
    ):
        tree = rc.fit_grid(
            features,
            connectivity=4,
            model=model,
            mode=mode,
            threshold=threshold,
            alpha=1.0,
            standardize=False,
        )
        labels = tree.cut(alpha=1.0)
        n_reg = int(np.unique(labels).size)
        pur = _majority_purity(labels, field_id)
        if key == "rosecut":
            assert n_reg == 235, f"expected 235 rosecut (t=0) regions, got {n_reg}"
            assert abs(pur - 81.46) < 0.05, f"unexpected purity {pur}"
        elif key == "rosecut_t05":
            assert n_reg == 200, f"expected 200 rosecut (t=0.5) regions, got {n_reg}"
            assert abs(pur - 79.03) < 0.05, f"unexpected purity {pur}"
        elif key == "global_greedy":
            assert n_reg == 61, f"expected 61 global_greedy regions, got {n_reg}"
            assert abs(pur - 54.43) < 0.05, f"unexpected purity {pur}"
        trees[key] = _serialize_tree(tree, binary=True)

    return {
        "shape": [side, side],
        "rgb_b64": _b64(rgb, "u1"),
        "field_id_b64": _b64(compact_field, "<u2"),
        "modes": trees,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    env_npz = os.environ.get("ROSECUT_DENMARK_NPZ")
    parser.add_argument("--denmark-npz", type=Path, default=Path(env_npz) if env_npz else None)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    examples = {
        "contraction": build_contraction_presets(),
        "tabular": build_tabular_example(),
        "spatial_synthetic": build_spatial_synthetic(),
        "gallery": build_gallery(),
        "benchmarks": build_benchmarks(),
    }
    examples_path = DATA_DIR / "examples.json"
    examples_path.write_text(json.dumps(examples, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {examples_path} ({examples_path.stat().st_size / 1024:.1f} KiB)")

    denmark = build_denmark_128(args.denmark_npz)
    if denmark is not None:
        denmark_path = DATA_DIR / "denmark_128.json"
        denmark_path.write_text(json.dumps(denmark, separators=(",", ":")), encoding="utf-8")
        print(f"Wrote {denmark_path} ({denmark_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
