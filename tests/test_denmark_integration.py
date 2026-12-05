"""Integration test against a 2024 Danish AlphaEarth crop (when provided locally)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import rosecut as rc

_ENV_DENMARK_NPZ = os.environ.get("ROSECUT_DENMARK_NPZ")
DENMARK_NPZ = Path(_ENV_DENMARK_NPZ) if _ENV_DENMARK_NPZ else None


def _decode_alphaearth(encoded: np.ndarray) -> np.ndarray:
    raw = encoded.astype(np.float64)
    decoded = np.sign(raw) * (raw / 127.5) ** 2
    return decoded


def _majority_purity(regions: np.ndarray, reference: np.ndarray) -> float:
    valid = (regions >= 0) & (reference >= 0)
    reg = regions[valid].astype(np.int64)
    ref = reference[valid].astype(np.int64)
    classes = int(ref.max()) + 1
    pairs, counts = np.unique(reg * classes + ref, return_counts=True)
    best = np.zeros(int(reg.max()) + 1, dtype=np.int64)
    np.maximum.at(best, pairs // classes, counts)
    return float(best.sum() / valid.sum())


@pytest.mark.skipif(
    DENMARK_NPZ is None or not DENMARK_NPZ.exists(),
    reason="Set ROSECUT_DENMARK_NPZ to run the Denmark integration test",
)
def test_denmark_128x128_crop_parity_and_determinism() -> None:
    assert DENMARK_NPZ is not None
    side = 128
    with np.load(DENMARK_NPZ, allow_pickle=False) as data:
        raster = data["encoded"]
        row, col = ((length - side) // 2 for length in raster.shape[:2])
        crop = raster[row : row + side, col : col + side]
        field_id = data["field_id"][row : row + side, col : col + side]

    features = _decode_alphaearth(crop)
    model = rc.Gaussian(variance=1.0, prior_variance=1.0)

    # Unconditional RoseCut (`rosecut`, t=0) should match the 235 regions & ~81.5% field purity.
    t1 = rc.fit_grid(
        features,
        connectivity=4,
        model=model,
        mode="rosecut",
        alpha=1.0,
        standardize=True,
        n_jobs=1,
    )
    t8 = rc.fit_grid(
        features,
        connectivity=4,
        model=model,
        mode="rosecut",
        alpha=1.0,
        standardize=True,
        n_jobs=8,
    )
    labels_1 = t1.cut(alpha=1.0)
    labels_8 = t8.cut(alpha=1.0)
    assert np.array_equal(labels_1, labels_8)
    assert np.unique(labels_1).size == 235
    purity_full = _majority_purity(labels_1, field_id)
    assert purity_full > 0.80

    # Thresholded RoseCut (threshold=0.5) preserves high purity and allows coarsening.
    ts = rc.fit_grid(
        features,
        connectivity=4,
        model=model,
        mode="rosecut",
        threshold=0.5,
        alpha=1.0,
        standardize=True,
        n_jobs=8,
    )
    labels_ts = ts.cut(alpha=1.0)
    assert _majority_purity(labels_ts, field_id) > 0.75
    assert np.unique(ts.cut_k(62)).size <= 64

    # Global greedy baseline should match the reference 61 regions on this 128x128 crop.
    gr = rc.fit_grid(
        features,
        connectivity=4,
        model=model,
        mode="global_greedy",
        alpha=1.0,
        standardize=True,
    )
    labels_gr = gr.cut(alpha=1.0)
    assert np.unique(labels_gr).size == 61
    assert 0.50 < _majority_purity(labels_gr, field_id) < 0.60
