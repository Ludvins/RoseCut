"""RoseCut: Parallel Bayesian hierarchical clustering on sparse graphs with optimal tree cuts."""

from rosecut.estimator import RoseCut, fit, fit_grid
from rosecut.graphs import as_edge_list, grid_graph, knn_graph, radius_graph
from rosecut.hierarchy import CutResult, CutSummary, Hierarchy
from rosecut.models import (
    NIG,
    BetaBernoulli,
    Composite,
    DirichletMultinomial,
    Gaussian,
)

__version__ = "0.1.0"

__all__ = [
    "BetaBernoulli",
    "Composite",
    "CutResult",
    "CutSummary",
    "DirichletMultinomial",
    "Gaussian",
    "Hierarchy",
    "NIG",
    "RoseCut",
    "__version__",
    "as_edge_list",
    "fit",
    "fit_grid",
    "grid_graph",
    "knn_graph",
    "radius_graph",
]
