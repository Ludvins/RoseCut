"""Saved RoseCut hierarchy wrapper and O(N) optimal tree-cut helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rosecut import _rosecut


@dataclass(frozen=True)
class CutResult:
    """Result of an optimal hierarchy cut."""

    labels: NDArray[np.int32]
    n_clusters: int
    log_score: float
    alpha: float
    log_alpha: float


@dataclass(frozen=True)
class CutSummary:
    """Summary entry along a concentration sweep."""

    alpha: float
    log_alpha: float
    n_clusters: int
    log_score: float


class Hierarchy:
    """Compact saved rose-tree hierarchy supporting O(N) re-cutting at arbitrary scales."""

    def __init__(
        self,
        raw: _rosecut.Hierarchy,
        *,
        grid_shape: tuple[int, ...] | None = None,
        index_map: NDArray[np.int32] | None = None,
    ) -> None:
        self._raw = raw
        self._grid_shape = grid_shape
        self._index_map = index_map

    @property
    def n_leaves(self) -> int:
        return self._raw.n_leaves

    @property
    def n_nodes(self) -> int:
        return self._raw.n_nodes

    @property
    def n_roots(self) -> int:
        return self._raw.n_roots

    @property
    def alpha_build(self) -> float:
        return self._raw.alpha_build

    @property
    def log_leaf_const(self) -> float:
        return self._raw.log_leaf_const

    @property
    def n_rounds(self) -> int:
        return self._raw.n_rounds

    @property
    def stage1_rounds(self) -> int:
        return self._raw.stage1_rounds

    @property
    def edges_scored(self) -> int:
        return self._raw.edges_scored

    @property
    def parents_built(self) -> int:
        return self._raw.parents_built

    @property
    def parents(self) -> NDArray[np.int32]:
        return self._raw.parents()

    @property
    def weights(self) -> NDArray[np.float64]:
        return self._raw.weights()

    @property
    def levels(self) -> list[tuple[int, int]]:
        return self._raw.levels()

    def _expand_labels(self, labels: NDArray[np.int32]) -> NDArray[np.int32]:
        if self._grid_shape is None or self._index_map is None:
            return labels
        out = np.full(self._grid_shape, -1, dtype=np.int32)
        valid = self._index_map >= 0
        out[valid] = labels[self._index_map[valid]]
        return out

    def cut(
        self,
        alpha: float | None = None,
        *,
        log_alpha: float | None = None,
        relabel: bool = True,
    ) -> NDArray[np.int32]:
        """Returns cluster labels for the optimal cut at concentration ``alpha`` or ``log_alpha``.

        Defaults to ``self.alpha_build`` when both ``alpha`` and ``log_alpha`` are ``None``.
        """
        return self.cut_with_score(alpha=alpha, log_alpha=log_alpha, relabel=relabel).labels

    def cut_with_score(
        self,
        alpha: float | None = None,
        *,
        log_alpha: float | None = None,
        relabel: bool = True,
    ) -> CutResult:
        """Returns the optimal cut at ``alpha`` (or ``log_alpha``) with score metadata.

        Defaults to ``self.alpha_build`` when both ``alpha`` and ``log_alpha`` are ``None``.
        """
        labels, n_clusters, log_score, alpha_used, log_alpha_used = self._raw.cut(
            alpha, log_alpha, relabel
        )
        return CutResult(
            labels=self._expand_labels(labels),
            n_clusters=n_clusters,
            log_score=log_score,
            alpha=alpha_used,
            log_alpha=log_alpha_used,
        )

    def cut_k(self, n_clusters: int, *, relabel: bool = True) -> NDArray[np.int32]:
        """Binary-searches concentration ``alpha`` to match ``n_clusters`` closely."""
        labels, _, _, _, _ = self._raw.cut_k(int(n_clusters), relabel)
        return self._expand_labels(labels)

    def cut_k_with_score(self, n_clusters: int, *, relabel: bool = True) -> CutResult:
        """Like :meth:`cut_k`, returning full :class:`CutResult` metadata."""
        labels, actual_k, log_score, alpha_used, log_alpha_used = self._raw.cut_k(
            int(n_clusters), relabel
        )
        return CutResult(
            labels=self._expand_labels(labels),
            n_clusters=actual_k,
            log_score=log_score,
            alpha=alpha_used,
            log_alpha=log_alpha_used,
        )

    def cut_path(
        self,
        *,
        log_alphas: Sequence[float] | None = None,
        n_steps: int = 20,
    ) -> list[CutSummary]:
        """Evaluates optimal cuts across a grid of log-concentrations."""
        arg = None if log_alphas is None else [float(v) for v in log_alphas]
        rows = self._raw.cut_path(arg, int(n_steps))
        return [
            CutSummary(
                alpha=alpha,
                log_alpha=log_alpha,
                n_clusters=n_clusters,
                log_score=log_score,
            )
            for alpha, log_alpha, n_clusters, log_score in rows
        ]

    def to_scipy_linkage(self) -> NDArray[np.float64]:
        """Converts the rose tree into a binary ``(N - 1, 4)`` SciPy linkage matrix.

        Multi-child rose-tree merges are binarized deterministically at their contraction
        round height (or sequential merge step for greedy single-level hierarchies).
        Disconnected roots are joined at the top. Useful for visualization with
        ``scipy.cluster.hierarchy.dendrogram``.
        """
        n = self.n_leaves
        if n <= 1:
            return np.empty((0, 4), dtype=np.float64)

        parents = self.parents
        children: list[list[int]] = [[] for _ in range(len(parents))]
        for cid, pid in enumerate(parents):
            if pid >= 0:
                children[int(pid)].append(cid)

        leaf_counts = np.zeros(len(parents), dtype=np.int64)
        leaf_counts[:n] = 1
        for start, end in self.levels:
            for nid in range(start, end):
                leaf_counts[nid] = sum(leaf_counts[c] for c in children[nid])

        rows: list[list[float]] = []
        scipy_id: dict[int, int] = {i: i for i in range(n)}
        next_id = n
        is_sequential = (
            len(self.levels) == 1
            and self.n_rounds == self.parents_built
            and self.parents_built > 1
        )

        for round_idx, (start, end) in enumerate(self.levels, start=1):
            for step_offset, nid in enumerate(range(start, end), start=1):
                height = float(step_offset if is_sequential else round_idx)
                ch = children[nid]
                cur = scipy_id[ch[0]]
                cur_size = int(leaf_counts[ch[0]])
                for idx in range(1, len(ch)):
                    other = scipy_id[ch[idx]]
                    cur_size += int(leaf_counts[ch[idx]])
                    rows.append([float(cur), float(other), height, float(cur_size)])
                    cur = next_id
                    next_id += 1
                scipy_id[nid] = cur

        roots = [int(i) for i, p in enumerate(parents) if p < 0]
        if len(roots) > 1:
            max_height = self.parents_built if is_sequential else len(self.levels)
            top_height = float(max_height + 1)
            cur = scipy_id[roots[0]]
            cur_size = int(leaf_counts[roots[0]])
            for r in roots[1:]:
                other = scipy_id[r]
                cur_size += int(leaf_counts[r])
                rows.append([float(cur), float(other), top_height, float(cur_size)])
                cur = next_id
                next_id += 1

        return np.asarray(rows, dtype=np.float64)

    def __repr__(self) -> str:
        return (
            f"Hierarchy(n_leaves={self.n_leaves}, n_nodes={self.n_nodes}, "
            f"n_roots={self.n_roots}, n_rounds={self.n_rounds})"
        )
