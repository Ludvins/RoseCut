"""Conjugate Bayesian likelihood configurations and empirical-Bayes defaults."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Gaussian:
    """Isotropic conjugate Gaussian model with known noise variance.

    Parameters
    ----------
    variance:
        Within-cluster observation noise variance ``sigma^2 > 0``.
    prior_variance:
        Prior variance ``tau^2 > 0`` on the cluster mean. If ``None``, defaults to
        ``1.0`` when features are standardized or ``max(1.0, mean column variance)`` otherwise.
    prior_mean:
        Optional prior mean vector (scalar broadcast or length ``D``). Defaults to zeros.
    """

    variance: float = 1.0
    prior_variance: float | None = None
    prior_mean: Sequence[float] | float | None = None


@dataclass(frozen=True)
class NIG:
    """Diagonal Normal-Inverse-Gamma conjugate model (unknown mean and variance).

    Parameters
    ----------
    kappa0:
        Prior mean precision weight (virtual sample count for the mean).
    a0:
        Inverse-Gamma shape parameter (> 0).
    b0:
        Inverse-Gamma scale parameter (> 0, scalar or length ``D``). If ``None``,
        uses ``0.25 * a0 * var(X)`` (floor ``1e-6``) as an empirical-Bayes scale.
    prior_mean:
        Optional prior mean vector (scalar broadcast or length ``D``). Defaults to zeros.
    """

    kappa0: float = 0.01
    a0: float = 1.0
    b0: Sequence[float] | float | None = None
    prior_mean: Sequence[float] | float | None = None


@dataclass(frozen=True)
class DirichletMultinomial:
    """Dirichlet-Multinomial conjugate model for non-negative count or histogram vectors."""

    concentration: Sequence[float] | float = 0.5


@dataclass(frozen=True)
class BetaBernoulli:
    """Beta-Bernoulli conjugate model for binary ``{0, 1}`` or ``[0, 1]`` features."""

    a0: Sequence[float] | float = 0.5
    b0: Sequence[float] | float = 0.5


BaseModelConfig = Gaussian | NIG | DirichletMultinomial | BetaBernoulli
ColumnSelector = slice | tuple[int, int] | Sequence[int]


@dataclass(frozen=True)
class Composite:
    """Product of independent conjugate models over disjoint column blocks.

    Each entry in ``blocks`` is ``(columns, model)`` where ``columns`` is a
    ``slice(start, stop)``, a ``(start, stop)`` tuple, or a sequence of integer indices.
    """

    blocks: Sequence[tuple[ColumnSelector, BaseModelConfig]]


ModelConfig = str | BaseModelConfig | Composite


def _expand_vector(
    value: Sequence[float] | float | None, dims: int, name: str
) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [float(value)] * dims
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != dims:
        raise ValueError(f"{name} must be a scalar or 1D sequence of length {dims}")
    return arr.tolist()


def _safe_standardize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    if x.shape[0] == 0:
        return np.ascontiguousarray(x, dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where((~np.isfinite(std)) | (std <= 1e-12), 1.0, std)
    return np.ascontiguousarray((x - mean) / std, dtype=np.float64)


def _model_from_name(name: str) -> BaseModelConfig:
    key = name.lower()
    if key == "nig":
        return NIG()
    if key == "gaussian":
        return Gaussian()
    if key in ("dirichlet_multinomial", "multinomial", "dm"):
        return DirichletMultinomial()
    if key in ("beta_bernoulli", "bernoulli", "bb"):
        return BetaBernoulli()
    raise ValueError(
        f"unknown model name {name!r}; expected 'nig', 'gaussian', "
        "'dirichlet_multinomial', or 'beta_bernoulli'"
    )


def _base_model_to_spec(cfg: BaseModelConfig, x_block: NDArray[np.float64]) -> dict[str, Any]:
    dims = x_block.shape[1]
    if isinstance(cfg, Gaussian):
        col_var = float(np.mean(np.var(x_block, axis=0))) if x_block.shape[0] > 0 else 1.0
        prior_var = (
            float(cfg.prior_variance)
            if cfg.prior_variance is not None
            else max(1.0, col_var)
        )
        prior_mean = _expand_vector(cfg.prior_mean, dims, "prior_mean")
        return {
            "kind": "gaussian",
            "dims": dims,
            "variance": float(cfg.variance),
            "prior_variance": prior_var,
            "prior_mean": prior_mean,
        }
    if isinstance(cfg, NIG):
        if cfg.b0 is None:
            col_var = np.var(x_block, axis=0) if x_block.shape[0] > 0 else np.ones(dims)
            b0 = (0.25 * cfg.a0 * np.maximum(col_var, 1e-6)).tolist()
        else:
            b0 = _expand_vector(cfg.b0, dims, "b0")
        prior_mean = _expand_vector(cfg.prior_mean, dims, "prior_mean")
        return {
            "kind": "nig",
            "dims": dims,
            "kappa0": float(cfg.kappa0),
            "a0": float(cfg.a0),
            "b0": b0,
            "prior_mean": prior_mean,
        }
    if isinstance(cfg, DirichletMultinomial):
        conc = _expand_vector(cfg.concentration, dims, "concentration")
        return {"kind": "dirichlet_multinomial", "dims": dims, "concentration": conc}
    if isinstance(cfg, BetaBernoulli):
        a0 = _expand_vector(cfg.a0, dims, "a0")
        b0 = _expand_vector(cfg.b0, dims, "b0")
        return {"kind": "beta_bernoulli", "dims": dims, "a0": a0, "b0": b0}
    raise TypeError(f"unsupported model config type: {type(cfg).__name__}")


def _resolve_block_indices(selector: ColumnSelector, total_dims: int) -> list[int]:
    if isinstance(selector, slice):
        indices = list(range(*selector.indices(total_dims)))
        if not indices:
            raise ValueError(f"empty column slice {selector!r} for {total_dims} features")
        return indices
    if (
        isinstance(selector, tuple)
        and len(selector) == 2
        and all(isinstance(v, (int, np.integer)) for v in selector)
    ):
        start, stop = int(selector[0]), int(selector[1])
        if start < 0 or stop <= start or stop > total_dims:
            raise ValueError(f"invalid column range ({start}, {stop}) for {total_dims} features")
        return list(range(start, stop))
    indices = [int(i) for i in selector]
    if not indices or any(i < 0 or i >= total_dims for i in indices):
        raise ValueError(f"invalid column indices {indices} for {total_dims} features")
    if len(set(indices)) != len(indices):
        raise ValueError(f"duplicate column indices in block selector: {indices}")
    return indices


def prepare_features_and_model(
    x: ArrayLike,
    model: ModelConfig,
    standardize: str | bool = "auto",
    *,
    is_grid: bool = False,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Validates features, applies standardization if requested, and builds a Rust model spec."""
    if standardize not in ("auto", True, False):
        raise ValueError(f"standardize must be 'auto', True, or False (got {standardize!r})")

    arr = np.asarray(x, dtype=np.float64)
    if is_grid:
        if arr.ndim not in (3, 4):
            raise ValueError(f"expected 3D or 4D grid feature array (got {arr.ndim}D)")
    elif arr.ndim != 2:
        raise ValueError(f"expected 2D feature array (got {arr.ndim}D)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("input features contain NaN or infinite values")

    cfg = _model_from_name(model) if isinstance(model, str) else model
    dims = arr.shape[-1]
    if dims == 0:
        raise ValueError("input features must have at least 1 column")
    flat = arr.reshape(-1, dims)

    if isinstance(cfg, Composite):
        if standardize is True:
            raise ValueError(
                "standardize=True is not supported for Composite models; "
                "standardize continuous columns before passing or use NIG/Gaussian per block"
            )
        if not cfg.blocks:
            raise ValueError("Composite model requires at least one block")
        reordered_cols: list[NDArray[np.float64]] = []
        block_specs: list[tuple[int, int, dict[str, Any]]] = []
        seen: set[int] = set()
        cursor = 0
        for selector, sub_cfg in cfg.blocks:
            cols = _resolve_block_indices(selector, dims)
            if seen.intersection(cols):
                raise ValueError("Composite model blocks must have disjoint columns")
            seen.update(cols)
            sub_flat = np.ascontiguousarray(flat[:, cols], dtype=np.float64)
            is_unconfigured_gauss = (
                isinstance(sub_cfg, Gaussian)
                and sub_cfg.prior_variance is None
                and sub_cfg.prior_mean is None
            )
            is_unconfigured_nig = (
                isinstance(sub_cfg, NIG)
                and sub_cfg.b0 is None
                and sub_cfg.prior_mean is None
            )
            if standardize == "auto" and (is_unconfigured_gauss or is_unconfigured_nig):
                sub_flat = _safe_standardize(sub_flat)
            spec = _base_model_to_spec(sub_cfg, sub_flat)
            reordered_cols.append(sub_flat)
            next_cursor = cursor + len(cols)
            block_specs.append((cursor, next_cursor, spec))
            cursor = next_cursor

        packed = np.ascontiguousarray(np.hstack(reordered_cols), dtype=np.float64)
        out_arr = packed.reshape(*arr.shape[:-1], cursor)
        return out_arr, {"kind": "composite", "dims": cursor, "blocks": block_specs}

    if isinstance(cfg, (DirichletMultinomial, BetaBernoulli)):
        if standardize is True:
            raise ValueError(f"standardize=True is incompatible with {type(cfg).__name__}")
        out_arr = np.ascontiguousarray(arr, dtype=np.float64)
        return out_arr, _base_model_to_spec(cfg, out_arr.reshape(-1, dims))

    if isinstance(cfg, Gaussian):
        auto_std = cfg.prior_variance is None and cfg.prior_mean is None
    elif isinstance(cfg, NIG):
        auto_std = cfg.b0 is None and cfg.prior_mean is None
    else:
        raise TypeError(f"unsupported model config: {model!r}")

    do_std = standardize is True or (standardize == "auto" and auto_std)
    if do_std:
        flat_out = _safe_standardize(flat)
        out_arr = flat_out.reshape(arr.shape)
    else:
        out_arr = np.ascontiguousarray(arr, dtype=np.float64)

    return out_arr, _base_model_to_spec(cfg, out_arr.reshape(-1, dims))
