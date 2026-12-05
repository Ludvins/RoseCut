"""Functional entry points and scikit-learn compatible estimator."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from sklearn.base import BaseEstimator, ClusterMixin

from rosecut import _rosecut
from rosecut.graphs import as_edge_list, knn_graph
from rosecut.hierarchy import Hierarchy
from rosecut.models import ModelConfig, prepare_features_and_model

EdgesInput = (
    tuple[ArrayLike, ArrayLike] | ArrayLike | sparse.spmatrix | sparse.sparray
)


def _validate_n_jobs(n_jobs: int | None) -> int | None:
    if n_jobs is None:
        return None
    val = int(n_jobs)
    if val == -1:
        return None
    if val < 1:
        raise ValueError(f"n_jobs must be >= 1, -1, or None (got {n_jobs})")
    return val


def fit(
    x: ArrayLike,
    edges: EdgesInput | None = None,
    *,
    model: ModelConfig = "nig",
    mode: str = "rosecut",
    alpha: float = 1.0,
    threshold: float | None = None,
    k: int = 15,
    metric: str = "euclidean",
    knn_mode: str = "union",
    standardize: str | bool = "auto",
    n_jobs: int | None = None,
) -> Hierarchy:
    """Clusters observations on a provided sparse graph or an automatic k-NN graph.

    Parameters
    ----------
    x:
        Feature matrix of shape ``(n_samples, n_features)``.
    edges:
        Optional undirected graph as ``(u, v)``, ``(m, 2)`` array, or SciPy sparse matrix.
        When ``None``, builds a symmetric ``k``-NN graph from the prepared features.
    model:
        Conjugate likelihood family: ``"nig"`` (default), ``"gaussian"``,
        ``"dirichlet_multinomial"``, ``"beta_bernoulli"``, or a config object.
    mode:
        Hierarchy construction rule: ``"rosecut"`` (default parallel rose-tree contraction
        to one root per component) or ``"global_greedy"`` (serial global max-heap BHC).
    alpha:
        Build-time concentration parameter (> 0).
    threshold:
        Optional merge posterior probability threshold in ``[0, 1)``.
        Defaults to ``0.0`` for ``"rosecut"`` (guaranteed ``<= ceil(log2 N)`` rounds) and
        ``0.5`` for ``"global_greedy"``. When ``> 0`` under ``"rosecut"``, contracts edges
        exceeding ``threshold`` first before completing unconditionally to one root.
    k, metric, knn_mode:
        Parameters passed to :func:`rosecut.knn_graph` when ``edges is None``.
    standardize:
        ``"auto"`` (default) centers and scales continuous models lacking explicit priors.
    n_jobs:
        Worker thread count (``None`` or ``-1`` uses all available CPU cores).
    """
    threads = _validate_n_jobs(n_jobs)
    x_prep, spec = prepare_features_and_model(x, model, standardize=standardize, is_grid=False)
    n_samples = x_prep.shape[0]
    if edges is None:
        u, v = knn_graph(x_prep, k=k, metric=metric, mode=knn_mode, n_jobs=threads)
    else:
        u, v = as_edge_list(edges, n_samples)

    raw = _rosecut.fit_graph_py(
        x_prep,
        u,
        v,
        spec,
        float(alpha),
        mode,
        None if threshold is None else float(threshold),
        threads,
    )
    return Hierarchy(raw)


def fit_grid(
    data: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    connectivity: int | None = None,
    model: ModelConfig = "gaussian",
    mode: str = "rosecut",
    alpha: float = 1.0,
    threshold: float | None = None,
    standardize: str | bool = "auto",
    n_jobs: int | None = None,
) -> Hierarchy:
    """Clusters a 2D image ``(H, W, C)`` or 3D volume ``(D, H, W, C)`` directly in Rust.

    Masked-out positions (``mask == False``) receive label ``-1`` on ``cut()`` / ``cut_k()``.
    """
    threads = _validate_n_jobs(n_jobs)
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    if arr.ndim not in (3, 4):
        raise ValueError(
            f"fit_grid expects 2D/3D spatial data (+ channel dim), got shape {arr.shape}"
        )

    spatial_shape = arr.shape[:-1]
    mask_arr: NDArray[np.bool_] | None = None
    if mask is not None:
        mask_arr = np.ascontiguousarray(mask, dtype=np.bool_)
        if mask_arr.shape != spatial_shape:
            raise ValueError(
                f"mask shape {mask_arr.shape} does not match spatial shape {spatial_shape}"
            )

    if mask_arr is None:
        prep_arr, spec = prepare_features_and_model(
            arr, model, standardize=standardize, is_grid=True
        )
    else:
        valid_flat = arr[mask_arr]
        prep_valid, spec = prepare_features_and_model(
            valid_flat, model, standardize=standardize, is_grid=False
        )
        prep_arr = np.zeros((*spatial_shape, prep_valid.shape[1]), dtype=np.float64)
        prep_arr[mask_arr] = prep_valid

    thresh_arg = None if threshold is None else float(threshold)
    if len(spatial_shape) == 2:
        conn = 4 if connectivity is None else int(connectivity)
        if conn not in (4, 8):
            raise ValueError(f"2D grid connectivity must be 4 or 8 (got {conn})")
        raw, index_map = _rosecut.fit_grid_2d_py(
            prep_arr, mask_arr, conn, spec, float(alpha), mode, thresh_arg, threads
        )
    else:
        conn = 6 if connectivity is None else int(connectivity)
        if conn not in (6, 26):
            raise ValueError(f"3D grid connectivity must be 6 or 26 (got {conn})")
        raw, index_map = _rosecut.fit_grid_3d_py(
            prep_arr, mask_arr, conn, spec, float(alpha), mode, thresh_arg, threads
        )
    return Hierarchy(raw, grid_shape=spatial_shape, index_map=index_map)


class RoseCut(ClusterMixin, BaseEstimator):
    """Scikit-learn compatible parallel Bayesian hierarchical clustering estimator."""

    def __init__(
        self,
        *,
        model: ModelConfig = "nig",
        mode: str = "rosecut",
        alpha: float = 1.0,
        threshold: float | None = None,
        n_clusters: int | None = None,
        k: int = 15,
        metric: str = "euclidean",
        knn_mode: str = "union",
        standardize: str | bool = "auto",
        n_jobs: int | None = None,
    ) -> None:
        self.model = model
        self.mode = mode
        self.alpha = alpha
        self.threshold = threshold
        self.n_clusters = n_clusters
        self.k = k
        self.metric = metric
        self.knn_mode = knn_mode
        self.standardize = standardize
        self.n_jobs = n_jobs

    def fit(
        self, X: ArrayLike, y: ArrayLike | None = None, *, edges: EdgesInput | None = None
    ) -> RoseCut:
        """Fits the RoseCut hierarchy on ``X`` (and optional sparse ``edges``)."""
        del y
        self.hierarchy_ = fit(
            X,
            edges=edges,
            model=self.model,
            mode=self.mode,
            alpha=self.alpha,
            threshold=self.threshold,
            k=self.k,
            metric=self.metric,
            knn_mode=self.knn_mode,
            standardize=self.standardize,
            n_jobs=self.n_jobs,
        )
        if self.n_clusters is not None:
            self.labels_ = self.hierarchy_.cut_k(self.n_clusters)
        else:
            self.labels_ = self.hierarchy_.cut(alpha=self.alpha)
        self.n_clusters_ = int(np.unique(self.labels_).size)
        return self

    def fit_predict(
        self, X: ArrayLike, y: ArrayLike | None = None, *, edges: EdgesInput | None = None
    ) -> NDArray[np.int32]:
        """Fits the hierarchy and returns the cluster labels."""
        return self.fit(X, y=y, edges=edges).labels_

    def cut(
        self, alpha: float | None = None, *, log_alpha: float | None = None
    ) -> NDArray[np.int32]:
        """Returns a cut of the fitted hierarchy at concentration ``alpha`` or ``log_alpha``."""
        if not hasattr(self, "hierarchy_"):
            raise RuntimeError("RoseCut instance is not fitted yet; call fit() first")
        return self.hierarchy_.cut(alpha=alpha, log_alpha=log_alpha)

    def cut_k(self, n_clusters: int) -> NDArray[np.int32]:
        """Returns a cut of the fitted hierarchy matching ``n_clusters``."""
        if not hasattr(self, "hierarchy_"):
            raise RuntimeError("RoseCut instance is not fitted yet; call fit() first")
        return self.hierarchy_.cut_k(n_clusters)
