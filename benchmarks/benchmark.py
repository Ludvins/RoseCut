"""Benchmarks isolating algorithmic and multicore speedups in RoseCut vs Global Greedy BHC."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import rosecut as rc
from sklearn.metrics import adjusted_rand_score


def _env_path(var_name: str) -> Path | None:
    val = os.environ.get(var_name)
    return Path(val) if val else None


DEFAULT_JUTLAND_NPZ = _env_path("ROSECUT_DENMARK_NPZ")
DEFAULT_REF_2M_JSON = _env_path("ROSECUT_REF_2M_JSON")
DEFAULT_REF_128_JSON = _env_path("ROSECUT_REF_128_JSON")


def decode_and_standardize_alphaearth(encoded: np.ndarray) -> np.ndarray:
    """Decodes int8 AlphaEarth embeddings and z-scores per channel (matching benchmark_denmark)."""
    dims = encoded.shape[-1]
    flat = encoded.reshape(-1, dims)
    raw = flat.astype(np.float64)
    decoded = np.sign(raw) * (raw / 127.5) ** 2
    mean = decoded.mean(axis=0)
    std = decoded.std(axis=0)
    std = np.where(std <= 1e-12, 1.0, std)
    out = np.ascontiguousarray((decoded - mean) / std, dtype=np.float64)
    return out.reshape(encoded.shape)


def majority_purity(regions: np.ndarray, reference: np.ndarray) -> float:
    valid = (regions >= 0) & (reference >= 0)
    reg = regions[valid].astype(np.int64)
    ref = reference[valid].astype(np.int64)
    classes = int(ref.max()) + 1
    pairs, counts = np.unique(reg * classes + ref, return_counts=True)
    best = np.zeros(int(reg.max()) + 1, dtype=np.int64)
    np.maximum.at(best, pairs // classes, counts)
    return float(100.0 * best.sum() / valid.sum())


def bench_tabular_knn() -> None:
    print(
        "\n=== Tabular k-NN Benchmarks (D = 16, k = 15; isolated Rust Global Greedy vs RoseCut) ==="
    )
    rng = np.random.default_rng(2026)
    for n in (10_000, 50_000):
        n_clusters = 20
        centers = rng.normal(0.0, 5.0, size=(n_clusters, 16))
        idx = rng.integers(0, n_clusters, size=n)
        x = centers[idx] + rng.normal(0.0, 0.4, size=(n, 16))
        x_std = (x - x.mean(axis=0)) / x.std(axis=0)

        t0 = perf_counter()
        u, v = rc.knn_graph(x_std, k=15)
        knn_s = perf_counter() - t0
        print(f"\nN={n:,} (k-NN build={knn_s:.3f}s, edges={len(u):,}):")

        for model_name, model in (("nig", "nig"), ("gaussian", rc.Gaussian(1.0, 1.0))):
            # Warmup global_greedy once for fair timing.
            _ = rc.fit(x_std, edges=(u, v), model=model, mode="global_greedy", standardize=False)
            t_g0 = perf_counter()
            tg = rc.fit(x_std, edges=(u, v), model=model, mode="global_greedy", standardize=False)
            g_fit = perf_counter() - t_g0
            g_res = tg.cut_with_score(alpha=1.0)
            g_ari = adjusted_rand_score(idx, g_res.labels)
            print(
                f"  {model_name:<8s} | mode=global_greedy         | fit={g_fit:.4f}s | "
                f"scored={tg.edges_scored:>9,d} | clusters={g_res.n_clusters:>3d} | "
                f"ARI={g_ari:.4f} | vs_global_greedy=1.00x"
            )

            for label, threshold in (("rosecut (t=0)", 0.0), ("rosecut (t=0.5)", 0.5)):
                for threads in (1, 8):
                    _ = rc.fit(
                        x_std,
                        edges=(u, v),
                        model=model,
                        mode="rosecut",
                        threshold=threshold,
                        standardize=False,
                        n_jobs=threads,
                    )
                    t1 = perf_counter()
                    tree = rc.fit(
                        x_std,
                        edges=(u, v),
                        model=model,
                        mode="rosecut",
                        threshold=threshold,
                        standardize=False,
                        n_jobs=threads,
                    )
                    fit_s = perf_counter() - t1
                    res = tree.cut_with_score(alpha=1.0)
                    ari = adjusted_rand_score(idx, res.labels)
                    print(
                        f"  {model_name:<8s} | {label:<15s} ({threads}t) | fit={fit_s:.4f}s | "
                        f"scored={tree.edges_scored:>9,d} | clusters={res.n_clusters:>3d} | "
                        f"ARI={ari:.4f} | vs_global_greedy={g_fit / fit_s:.2f}x"
                    )


def bench_denmark_crop(npz_path: Path, ref_128_json: Path | None) -> None:
    print("\n=== 128 x 128 x 64 Denmark Crop (Same-Engine Rust Global Greedy vs RoseCut) ===")
    side = 128
    with np.load(npz_path, allow_pickle=False) as data:
        raster = data["encoded"]
        row, col = ((length - side) // 2 for length in raster.shape[:2])
        crop = raster[row : row + side, col : col + side]
        field_id = data["field_id"][row : row + side, col : col + side]

    features = decode_and_standardize_alphaearth(crop)
    model = rc.Gaussian(variance=1.0, prior_variance=1.0)

    if ref_128_json is not None and ref_128_json.exists():
        ref = json.loads(ref_128_json.read_text(encoding="utf-8"))
        print(
            f"Python/NumPy baseline: global_greedy={ref['greedy_s']:.3f}s "
            f"({ref['greedy_units']} units) | 1w={ref['single_worker_s']:.3f}s | "
            f"4w={ref['parallel_s']:.3f}s (startup={ref['worker_startup_s']:.3f}s, "
            f"{ref['parallel_units']} units)"
        )

    # Rust Global Greedy baseline (3 repeats)
    _ = rc.fit_grid(
        features, connectivity=4, model=model, mode="global_greedy", standardize=False
    )
    greedy_times = []
    greedy_tree = None
    greedy_labels = None
    for _ in range(3):
        t0 = perf_counter()
        greedy_tree = rc.fit_grid(
            features, connectivity=4, model=model, mode="global_greedy", standardize=False
        )
        greedy_labels = greedy_tree.cut(alpha=1.0)
        greedy_times.append(perf_counter() - t0)
    assert greedy_tree is not None and greedy_labels is not None
    greedy_med = median(greedy_times)
    print(
        f"global_greedy   | threads= 1 | median={greedy_med * 1e3:7.2f} ms | "
        f"scored={greedy_tree.edges_scored:>9,d} | regions={np.unique(greedy_labels).size:>3d} | "
        f"field_purity={majority_purity(greedy_labels, field_id):.2f}% | vs_global_greedy=1.00x"
    )

    for label, threshold in (("rosecut (t=0)", 0.0), ("rosecut (t=0.5)", 0.5)):
        for workers in (1, 2, 4, 8, 16):
            _ = rc.fit_grid(
                features,
                connectivity=4,
                model=model,
                mode="rosecut",
                threshold=threshold,
                alpha=1.0,
                standardize=False,
                n_jobs=workers,
            )
            times = []
            tree = None
            labels = None
            for _ in range(3):
                t0 = perf_counter()
                tree = rc.fit_grid(
                    features,
                    connectivity=4,
                    model=model,
                    mode="rosecut",
                    threshold=threshold,
                    alpha=1.0,
                    standardize=False,
                    n_jobs=workers,
                )
                labels = tree.cut(alpha=1.0)
                times.append(perf_counter() - t0)
            assert tree is not None and labels is not None
            med = median(times)
            purity = majority_purity(labels, field_id)
            print(
                f"{label:<15s} | threads={workers:>2d} | median={med * 1e3:7.2f} ms | "
                f"scored={tree.edges_scored:>9,d} | regions={np.unique(labels).size:>3d} | "
                f"field_purity={purity:.2f}% | vs_global_greedy={greedy_med / med:.2f}x"
            )


def bench_denmark_2m(
    npz_path: Path,
    ref_2m_json: Path | None,
    workers_list: list[int],
    repeats: int,
    *,
    run_greedy: bool,
) -> None:
    print("\n=== 2,000,000-Pixel (1000 x 2000 x 64) Jutland Map Benchmark ===")
    proc = psutil.Process()
    t_prep0 = perf_counter()
    with np.load(npz_path, allow_pickle=False) as data:
        encoded = data["encoded"]
        field_id = data["field_id"]
        crop_code = data["crop_code"]
    features = decode_and_standardize_alphaearth(encoded)
    del encoded
    prep_s = perf_counter() - t_prep0
    rss_after_prep = proc.memory_info().rss / (1024**3)
    print(f"Preparation (decode + standardize): {prep_s:.3f}s | RSS={rss_after_prep:.2f} GiB")

    if ref_2m_json is not None and ref_2m_json.exists():
        ref = json.loads(ref_2m_json.read_text(encoding="utf-8"))
        print("Python/NumPy baseline:")
        for row in ref["results"]:
            print(
                f"  ref workers={row['workers']:>2d} | "
                f"clustering={row['median_clustering_s']:.3f}s | "
                f"speedup={row['speedup']:.2f}x | startup={row['startup_s']:.3f}s | "
                f"units={row['output_units']:,}"
            )

    model = rc.Gaussian(variance=1.0, prior_variance=1.0)
    greedy_total = None
    if run_greedy:
        t0 = perf_counter()
        g_tree = rc.fit_grid(
            features,
            connectivity=4,
            model=model,
            mode="global_greedy",
            alpha=1.0,
            standardize=False,
        )
        t1 = perf_counter()
        g_labels = g_tree.cut(alpha=1.0)
        t2 = perf_counter()
        greedy_total = t2 - t0
        print(
            f"\nRust Global Greedy (1 thread): total={greedy_total:.3f}s "
            f"(fit={t1 - t0:.3f}s, cut={(t2 - t1) * 1e3:.1f}ms) | "
            f"scored={g_tree.edges_scored:,} | units={np.unique(g_labels).size:,} | "
            f"field={majority_purity(g_labels, field_id):.2f}% | "
            f"crop={majority_purity(g_labels, crop_code):.2f}% | "
            f"RSS={proc.memory_info().rss / (1024**3):.2f} GiB"
        )

    for label, threshold in (("rosecut (t=0)", 0.0), ("rosecut (t=0.5)", 0.5)):
        print(f"\nRoseCut {label}:")
        base_med = None
        for workers in workers_list:
            _ = rc.fit_grid(
                features,
                connectivity=4,
                model=model,
                mode="rosecut",
                threshold=threshold,
                alpha=1.0,
                standardize=False,
                n_jobs=workers,
            )
            fit_times = []
            cut_times = []
            total_times = []
            labels = None
            n_rounds = 0
            edges_scored = 0
            for _ in range(repeats):
                t0 = perf_counter()
                tree = rc.fit_grid(
                    features,
                    connectivity=4,
                    model=model,
                    mode="rosecut",
                    threshold=threshold,
                    alpha=1.0,
                    standardize=False,
                    n_jobs=workers,
                )
                t1 = perf_counter()
                labels = tree.cut(alpha=1.0)
                t2 = perf_counter()
                fit_times.append(t1 - t0)
                cut_times.append(t2 - t1)
                total_times.append(t2 - t0)
                n_rounds = tree.n_rounds
                edges_scored = tree.edges_scored

            med_total = median(total_times)
            med_fit = median(fit_times)
            med_cut = median(cut_times)
            if base_med is None:
                base_med = med_total
            mc_speedup = base_med / med_total
            vs_greedy = (
                f" | vs_global_greedy={greedy_total / med_total:.2f}x" if greedy_total else ""
            )
            assert labels is not None
            n_units = int(np.unique(labels).size)
            f_pur = majority_purity(labels, field_id)
            c_pur = majority_purity(labels, crop_code)
            rss_gb = proc.memory_info().rss / (1024**3)
            print(
                f"  threads={workers:>2d} | total={med_total:.3f}s (fit={med_fit:.3f}s, "
                f"cut={med_cut * 1e3:.1f}ms) | mc_speedup={mc_speedup:.2f}x{vs_greedy} | "
                f"rounds={n_rounds} | scored={edges_scored:,} | units={n_units:,} | "
                f"field={f_pur:.2f}% | crop={c_pur:.2f}% | RSS={rss_gb:.2f} GiB"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--denmark-npz", type=Path, default=DEFAULT_JUTLAND_NPZ)
    parser.add_argument("--ref-2m-json", type=Path, default=DEFAULT_REF_2M_JSON)
    parser.add_argument("--ref-128-json", type=Path, default=DEFAULT_REF_128_JSON)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-2m", action="store_true")
    parser.add_argument("--with-greedy-2m", action="store_true")
    args = parser.parse_args()

    bench_tabular_knn()
    if args.denmark_npz is not None and args.denmark_npz.exists():
        bench_denmark_crop(args.denmark_npz, args.ref_128_json)
        if not args.skip_2m:
            bench_denmark_2m(
                args.denmark_npz,
                args.ref_2m_json,
                args.workers,
                args.repeats,
                run_greedy=args.with_greedy_2m,
            )
    else:
        print(
            "\nDenmark dataset not provided/found; pass --denmark-npz or set ROSECUT_DENMARK_NPZ "
            "to run spatial benchmarks."
        )


if __name__ == "__main__":
    main()
