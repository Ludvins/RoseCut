from typing import Any

import numpy as np
from numpy.typing import NDArray

class Hierarchy:
    @property
    def n_leaves(self) -> int: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def n_roots(self) -> int: ...
    @property
    def alpha_build(self) -> float: ...
    @property
    def log_leaf_const(self) -> float: ...
    @property
    def n_rounds(self) -> int: ...
    @property
    def stage1_rounds(self) -> int: ...
    @property
    def edges_scored(self) -> int: ...
    @property
    def parents_built(self) -> int: ...
    def parents(self) -> NDArray[np.int32]: ...
    def weights(self) -> NDArray[np.float64]: ...
    def levels(self) -> list[tuple[int, int]]: ...
    def cut(
        self,
        alpha: float | None = None,
        log_alpha: float | None = None,
        relabel: bool = True,
    ) -> tuple[NDArray[np.int32], int, float, float, float]: ...
    def cut_k(
        self, target_k: int, relabel: bool = True
    ) -> tuple[NDArray[np.int32], int, float, float, float]: ...
    def cut_path(
        self, log_alphas: list[float] | None = None, n_steps: int = 20
    ) -> list[tuple[float, float, int, float]]: ...

def fit_graph_py(
    x: NDArray[np.float64],
    u: NDArray[np.uint32],
    v: NDArray[np.uint32],
    model_spec: dict[str, Any],
    alpha: float = 1.0,
    mode: str = "rosecut",
    threshold: float | None = None,
    n_jobs: int | None = None,
) -> Hierarchy: ...

def fit_grid_2d_py(
    data: NDArray[np.float64],
    mask: NDArray[np.bool_] | None,
    connectivity: int,
    model_spec: dict[str, Any],
    alpha: float = 1.0,
    mode: str = "rosecut",
    threshold: float | None = None,
    n_jobs: int | None = None,
) -> tuple[Hierarchy, NDArray[np.int32]]: ...

def fit_grid_3d_py(
    data: NDArray[np.float64],
    mask: NDArray[np.bool_] | None,
    connectivity: int,
    model_spec: dict[str, Any],
    alpha: float = 1.0,
    mode: str = "rosecut",
    threshold: float | None = None,
    n_jobs: int | None = None,
) -> tuple[Hierarchy, NDArray[np.int32]]: ...

def grid_edges_2d_py(
    height: int,
    width: int,
    connectivity: int = 4,
    mask: NDArray[np.bool_] | None = None,
) -> tuple[int, NDArray[np.uint32], NDArray[np.uint32], NDArray[np.int32]]: ...

def grid_edges_3d_py(
    depth: int,
    height: int,
    width: int,
    connectivity: int = 6,
    mask: NDArray[np.bool_] | None = None,
) -> tuple[int, NDArray[np.uint32], NDArray[np.uint32], NDArray[np.int32]]: ...
