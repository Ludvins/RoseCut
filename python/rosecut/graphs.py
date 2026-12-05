"""Sparse neighborhood graph construction utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

from rosecut import _rosecut


def as_edge_list(
    edges: tuple[ArrayLike, ArrayLike] | ArrayLike | sparse.spmatrix | sparse.sparray,
    n_samples: int,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """Normalizes ``(u, v)``, ``(M, 2)`` arrays, or SciPy sparse matrices into ``uint32`` edges."""
    if sparse.issparse(edges):
        coo = edges.tocoo()
        nz = coo.data != 0
        u = np.asarray(coo.row[nz], dtype=np.int64)
        v = np.asarray(coo.col[nz], dtype=np.int64)
    elif isinstance(edges, tuple) and len(edges) == 2:
        u = np.asarray(edges[0], dtype=np.int64)
        v = np.asarray(edges[1], dtype=np.int64)
    else:
        arr = np.asarray(edges, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(
                "edges must be a (u, v) tuple, an (M, 2) array, or a SciPy sparse matrix"
            )
        u = arr[:, 0]
        v = arr[:, 1]

    if u.ndim != 1 or v.ndim != 1 or u.shape[0] != v.shape[0]:
        raise ValueError("edge endpoint arrays must be 1D with equal length")
    if u.size > 0 and (u.min() < 0 or v.min() < 0 or u.max() >= n_samples or v.max() >= n_samples):
        raise ValueError(f"edge endpoints must lie in [0, {n_samples})")

    return (
        np.ascontiguousarray(u, dtype=np.uint32),
        np.ascontiguousarray(v, dtype=np.uint32),
    )


def _directed_to_undirected(
    neighbors: NDArray[np.int64], mode: str
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    n, k = neighbors.shape
    src = np.repeat(np.arange(n, dtype=np.int64), k)
    dst = neighbors.ravel()
    valid = (dst >= 0) & (dst != src)
    src = src[valid]
    dst = dst[valid]

    if mode == "union":
        return (
            np.ascontiguousarray(src, dtype=np.uint32),
            np.ascontiguousarray(dst, dtype=np.uint32),
        )
    if mode == "mutual":
        forward = src * n + dst
        backward = dst * n + src
        keep = (src < dst) & np.isin(forward, backward)
        return (
            np.ascontiguousarray(src[keep], dtype=np.uint32),
            np.ascontiguousarray(dst[keep], dtype=np.uint32),
        )
    raise ValueError(f"knn_mode must be 'union' or 'mutual' (got {mode!r})")


def knn_graph(
    x: ArrayLike,
    k: int = 15,
    *,
    metric: str = "euclidean",
    mode: str = "union",
    n_jobs: int | None = None,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """Builds an undirected k-nearest-neighbor graph for tabular or embedding data.

    Uses ``scipy.spatial.cKDTree`` for low-dimensional Euclidean queries and
    ``sklearn.neighbors.NearestNeighbors`` for higher dimensions or custom metrics.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D array (got {arr.ndim}D)")
    n, d = arr.shape
    if n <= 1:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)
    if k < 1:
        raise ValueError(f"k must be >= 1 (got {k})")
    k_eff = min(k, n - 1)

    if metric == "euclidean" and d <= 16:
        tree = cKDTree(arr)
        workers = -1 if n_jobs is None else n_jobs
        _, raw_idx = tree.query(arr, k=k_eff + 1, workers=workers)
        raw_idx = np.asarray(raw_idx, dtype=np.int64)
    else:
        nn = NearestNeighbors(n_neighbors=k_eff + 1, metric=metric, n_jobs=n_jobs)
        nn.fit(arr)
        raw_idx = nn.kneighbors(arr, return_distance=False)

    row_ids = np.arange(n, dtype=np.int64)[:, np.newaxis]
    is_self = raw_idx == row_ids
    has_self = is_self.any(axis=1)
    drop_col = np.where(has_self, is_self.argmax(axis=1), k_eff)
    col_grid = np.broadcast_to(np.arange(k_eff + 1), raw_idx.shape)
    idx = raw_idx[col_grid != drop_col[:, np.newaxis]].reshape(n, k_eff)

    return _directed_to_undirected(idx, mode)


def radius_graph(
    x: ArrayLike,
    radius: float,
    *,
    metric: str = "euclidean",
    n_jobs: int | None = None,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """Builds an undirected epsilon-neighborhood graph."""
    if radius <= 0.0:
        raise ValueError(f"radius must be > 0 (got {radius})")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D array (got {arr.ndim}D)")
    if arr.shape[0] <= 1:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)

    nn = NearestNeighbors(radius=radius, metric=metric, n_jobs=n_jobs)
    nn.fit(arr)
    adj = nn.radius_neighbors_graph(arr, mode="connectivity")
    adj = sparse.triu(adj, k=1)
    return as_edge_list(adj, arr.shape[0])


def grid_graph(
    shape: tuple[int, ...],
    *,
    connectivity: int | None = None,
    mask: ArrayLike | None = None,
) -> tuple[int, NDArray[np.uint32], NDArray[np.uint32], NDArray[np.int32]]:
    """Builds a 2D or 3D regular grid graph in Rust with optional boolean validity mask."""
    mask_arr: Any = None
    if len(shape) == 2:
        h, w = shape
        conn = 4 if connectivity is None else int(connectivity)
        if conn not in (4, 8):
            raise ValueError(f"2D grid connectivity must be 4 or 8 (got {conn})")
        if mask is not None:
            mask_arr = np.ascontiguousarray(mask, dtype=np.bool_)
        return _rosecut.grid_edges_2d_py(h, w, conn, mask_arr)
    if len(shape) == 3:
        d, h, w = shape
        conn = 6 if connectivity is None else int(connectivity)
        if conn not in (6, 26):
            raise ValueError(f"3D grid connectivity must be 6 or 26 (got {conn})")
        if mask is not None:
            mask_arr = np.ascontiguousarray(mask, dtype=np.bool_)
        return _rosecut.grid_edges_3d_py(d, h, w, conn, mask_arr)
    raise ValueError(f"grid shape must be 2D or 3D (got {shape!r})")
