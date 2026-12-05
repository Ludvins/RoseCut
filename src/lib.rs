//! RoseCut: Parallel Bayesian hierarchical clustering on sparse graphs with optimal tree cuts.

pub mod cut;
pub mod engine;
pub mod global_greedy;
pub mod graph;
pub mod math;
pub mod model;

#[cfg(feature = "python")]
mod python;

pub use cut::{CutOutput, CutSummary, best_cut, best_cut_log_alpha, cut_k, cut_path};
pub use engine::{BuildMode, BuildStats, FitConfig, HierarchyData, fit_graph};
pub use graph::{canonicalize_edges, grid_2d_edges, grid_3d_edges};
pub use model::{
    BaseModel, BetaBernoulliModel, CompositeModel, DirichletMultinomialModel, GaussianModel,
    ModelKind, NigModel,
};
