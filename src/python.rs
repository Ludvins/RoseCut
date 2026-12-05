//! PyO3 bindings exposing the Rust core as `rosecut._rosecut`.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::cut::{best_cut, best_cut_log_alpha, cut_k, cut_path};
use crate::engine::{BuildMode, FitConfig, HierarchyData, fit_graph};
use crate::graph::{grid_2d_edges, grid_3d_edges};
use crate::model::{
    BaseModel, BetaBernoulliModel, CompositeModel, DirichletMultinomialModel, GaussianModel,
    ModelKind, NigModel,
};

fn parse_mode(mode: &str) -> PyResult<BuildMode> {
    match mode {
        "rosecut" => Ok(BuildMode::RoseCut),
        "global_greedy" => Ok(BuildMode::GlobalGreedy),
        _ => Err(PyValueError::new_err(format!(
            "unknown build mode {mode:?}; expected 'rosecut' or 'global_greedy'"
        ))),
    }
}

fn resolve_threshold(mode: BuildMode, threshold: Option<f64>) -> f64 {
    threshold.unwrap_or(match mode {
        BuildMode::RoseCut => 0.0,
        BuildMode::GlobalGreedy => 0.5,
    })
}

fn parse_base_model(spec: &Bound<'_, PyDict>) -> PyResult<BaseModel> {
    let kind: String = spec
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("model spec missing 'kind'"))?
        .extract()?;

    match kind.as_str() {
        "gaussian" => {
            let dims: usize = spec
                .get_item("dims")?
                .ok_or_else(|| PyValueError::new_err("gaussian spec missing 'dims'"))?
                .extract()?;
            let variance: f64 = spec
                .get_item("variance")?
                .ok_or_else(|| PyValueError::new_err("gaussian spec missing 'variance'"))?
                .extract()?;
            let prior_variance: f64 = spec
                .get_item("prior_variance")?
                .ok_or_else(|| PyValueError::new_err("gaussian spec missing 'prior_variance'"))?
                .extract()?;
            let prior_mean: Option<Vec<f64>> = spec
                .get_item("prior_mean")?
                .map(|v| v.extract())
                .transpose()?
                .flatten();
            GaussianModel::new(dims, variance, prior_variance, prior_mean)
                .map(BaseModel::Gaussian)
                .map_err(PyValueError::new_err)
        }
        "nig" => {
            let dims: usize = spec
                .get_item("dims")?
                .ok_or_else(|| PyValueError::new_err("nig spec missing 'dims'"))?
                .extract()?;
            let kappa0: f64 = spec
                .get_item("kappa0")?
                .ok_or_else(|| PyValueError::new_err("nig spec missing 'kappa0'"))?
                .extract()?;
            let a0: f64 = spec
                .get_item("a0")?
                .ok_or_else(|| PyValueError::new_err("nig spec missing 'a0'"))?
                .extract()?;
            let b0: Vec<f64> = spec
                .get_item("b0")?
                .ok_or_else(|| PyValueError::new_err("nig spec missing 'b0'"))?
                .extract()?;
            let prior_mean: Option<Vec<f64>> = spec
                .get_item("prior_mean")?
                .map(|v| v.extract())
                .transpose()?
                .flatten();
            NigModel::new(dims, kappa0, a0, b0, prior_mean)
                .map(BaseModel::Nig)
                .map_err(PyValueError::new_err)
        }
        "dirichlet_multinomial" => {
            let dims: usize = spec
                .get_item("dims")?
                .ok_or_else(|| PyValueError::new_err("dirichlet_multinomial spec missing 'dims'"))?
                .extract()?;
            let concentration: Vec<f64> = spec
                .get_item("concentration")?
                .ok_or_else(|| {
                    PyValueError::new_err("dirichlet_multinomial spec missing 'concentration'")
                })?
                .extract()?;
            DirichletMultinomialModel::new(dims, concentration)
                .map(BaseModel::DirichletMultinomial)
                .map_err(PyValueError::new_err)
        }
        "beta_bernoulli" => {
            let dims: usize = spec
                .get_item("dims")?
                .ok_or_else(|| PyValueError::new_err("beta_bernoulli spec missing 'dims'"))?
                .extract()?;
            let a0: Vec<f64> = spec
                .get_item("a0")?
                .ok_or_else(|| PyValueError::new_err("beta_bernoulli spec missing 'a0'"))?
                .extract()?;
            let b0: Vec<f64> = spec
                .get_item("b0")?
                .ok_or_else(|| PyValueError::new_err("beta_bernoulli spec missing 'b0'"))?
                .extract()?;
            BetaBernoulliModel::new(dims, a0, b0)
                .map(BaseModel::BetaBernoulli)
                .map_err(PyValueError::new_err)
        }
        _ => Err(PyValueError::new_err(format!(
            "unknown base model {kind:?}"
        ))),
    }
}

fn parse_model_kind(spec: &Bound<'_, PyDict>) -> PyResult<ModelKind> {
    let kind: String = spec
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("model spec missing 'kind'"))?
        .extract()?;

    if kind == "composite" {
        let total_dims: usize = spec
            .get_item("dims")?
            .ok_or_else(|| PyValueError::new_err("composite spec missing 'dims'"))?
            .extract()?;
        let blocks_any = spec
            .get_item("blocks")?
            .ok_or_else(|| PyValueError::new_err("composite spec missing 'blocks'"))?;
        let blocks_vec: Vec<(usize, usize, Bound<'_, PyDict>)> = blocks_any.extract()?;
        let mut parsed = Vec::with_capacity(blocks_vec.len());
        for (start, end, sub_dict) in blocks_vec {
            parsed.push((start, end, parse_base_model(&sub_dict)?));
        }
        CompositeModel::new(total_dims, parsed)
            .map(ModelKind::Composite)
            .map_err(PyValueError::new_err)
    } else {
        parse_base_model(spec).map(ModelKind::Single)
    }
}

/// Saved RoseCut hierarchy exposed to Python.
#[pyclass(name = "Hierarchy", module = "rosecut._rosecut")]
pub struct PyHierarchy {
    inner: HierarchyData,
}

type PyCutTuple = (Py<PyArray1<i32>>, usize, f64, f64, f64);

#[pymethods]
impl PyHierarchy {
    #[getter]
    fn n_leaves(&self) -> usize {
        self.inner.n_leaves
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.n_nodes()
    }

    #[getter]
    fn n_roots(&self) -> usize {
        self.inner.n_roots()
    }

    #[getter]
    fn alpha_build(&self) -> f64 {
        self.inner.alpha_build
    }

    #[getter]
    fn log_leaf_const(&self) -> f64 {
        self.inner.log_leaf_const
    }

    #[getter]
    fn n_rounds(&self) -> usize {
        self.inner.stats.n_rounds
    }

    #[getter]
    fn stage1_rounds(&self) -> usize {
        self.inner.stats.stage1_rounds
    }

    #[getter]
    fn edges_scored(&self) -> usize {
        self.inner.stats.edges_scored
    }

    #[getter]
    fn parents_built(&self) -> usize {
        self.inner.stats.parents_built
    }

    fn parents<'py>(&self, py: Python<'py>) -> Py<PyArray1<i32>> {
        self.inner.parents.clone().into_pyarray(py).unbind()
    }

    fn weights<'py>(&self, py: Python<'py>) -> Py<PyArray1<f64>> {
        self.inner.weights.clone().into_pyarray(py).unbind()
    }

    fn levels(&self) -> Vec<(usize, usize)> {
        self.inner.levels.clone()
    }

    #[pyo3(signature = (alpha=None, log_alpha=None, relabel=true))]
    fn cut<'py>(
        &self,
        py: Python<'py>,
        alpha: Option<f64>,
        log_alpha: Option<f64>,
        relabel: bool,
    ) -> PyResult<PyCutTuple> {
        if alpha.is_some() && log_alpha.is_some() {
            return Err(PyValueError::new_err(
                "specify at most one of 'alpha' or 'log_alpha'",
            ));
        }
        let out = match (alpha, log_alpha) {
            (None, Some(la)) => best_cut_log_alpha(&self.inner, la, relabel),
            (Some(a), None) => best_cut(&self.inner, a, relabel),
            (None, None) => best_cut(&self.inner, self.inner.alpha_build, relabel),
            (Some(_), Some(_)) => unreachable!(),
        }
        .map_err(PyValueError::new_err)?;
        Ok((
            out.labels.into_pyarray(py).unbind(),
            out.n_clusters,
            out.log_score,
            out.alpha,
            out.log_alpha,
        ))
    }

    #[pyo3(signature = (target_k, relabel=true))]
    fn cut_k<'py>(&self, py: Python<'py>, target_k: usize, relabel: bool) -> PyResult<PyCutTuple> {
        let out = cut_k(&self.inner, target_k, relabel).map_err(PyValueError::new_err)?;
        Ok((
            out.labels.into_pyarray(py).unbind(),
            out.n_clusters,
            out.log_score,
            out.alpha,
            out.log_alpha,
        ))
    }

    #[pyo3(signature = (log_alphas=None, n_steps=20))]
    fn cut_path(
        &self,
        log_alphas: Option<Vec<f64>>,
        n_steps: usize,
    ) -> PyResult<Vec<(f64, f64, usize, f64)>> {
        let rows =
            cut_path(&self.inner, log_alphas.as_deref(), n_steps).map_err(PyValueError::new_err)?;
        Ok(rows
            .into_iter()
            .map(|r| (r.alpha, r.log_alpha, r.n_clusters, r.log_score))
            .collect())
    }
}

#[pyfunction]
#[pyo3(signature = (x, u, v, model_spec, alpha=1.0, mode="rosecut", threshold=None, n_jobs=None))]
#[allow(clippy::too_many_arguments)]
fn fit_graph_py<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    u: PyReadonlyArray1<'py, u32>,
    v: PyReadonlyArray1<'py, u32>,
    model_spec: &Bound<'py, PyDict>,
    alpha: f64,
    mode: &str,
    threshold: Option<f64>,
    n_jobs: Option<usize>,
) -> PyResult<PyHierarchy> {
    let shape = x.shape();
    let n_nodes = shape[0];
    let dims = shape[1];
    let model = parse_model_kind(model_spec)?;
    if model.dims() != dims {
        return Err(PyValueError::new_err(format!(
            "feature column count ({dims}) does not match model dims ({})",
            model.dims()
        )));
    }
    let build_mode = parse_mode(mode)?;
    let cfg = FitConfig {
        alpha,
        mode: build_mode,
        threshold: resolve_threshold(build_mode, threshold),
        n_threads: n_jobs,
    };

    let x_vec: Vec<f64> = if let Ok(s) = x.as_slice() {
        s.to_vec()
    } else {
        x.as_array().iter().copied().collect()
    };
    let u_vec: Vec<u32> = if let Ok(s) = u.as_slice() {
        s.to_vec()
    } else {
        u.as_array().iter().copied().collect()
    };
    let v_vec: Vec<u32> = if let Ok(s) = v.as_slice() {
        s.to_vec()
    } else {
        v.as_array().iter().copied().collect()
    };

    let data = py
        .detach(move || fit_graph(n_nodes, &x_vec, &u_vec, &v_vec, &model, &cfg))
        .map_err(PyValueError::new_err)?;
    Ok(PyHierarchy { inner: data })
}

#[pyfunction]
#[pyo3(signature = (data, mask, connectivity, model_spec, alpha=1.0, mode="rosecut", threshold=None, n_jobs=None))]
#[allow(clippy::too_many_arguments)]
fn fit_grid_2d_py<'py>(
    py: Python<'py>,
    data: PyReadonlyArray3<'py, f64>,
    mask: Option<PyReadonlyArray2<'py, bool>>,
    connectivity: u8,
    model_spec: &Bound<'py, PyDict>,
    alpha: f64,
    mode: &str,
    threshold: Option<f64>,
    n_jobs: Option<usize>,
) -> PyResult<(PyHierarchy, Py<PyArray2<i32>>)> {
    let shape = data.shape();
    let (height, width, dims) = (shape[0], shape[1], shape[2]);
    let model = parse_model_kind(model_spec)?;
    if model.dims() != dims {
        return Err(PyValueError::new_err(format!(
            "grid channel count ({dims}) does not match model dims ({})",
            model.dims()
        )));
    }
    let build_mode = parse_mode(mode)?;
    let cfg = FitConfig {
        alpha,
        mode: build_mode,
        threshold: resolve_threshold(build_mode, threshold),
        n_threads: n_jobs,
    };

    let mask_vec: Option<Vec<bool>> = match mask {
        Some(m) => {
            let ms = m.shape();
            if ms[0] != height || ms[1] != width {
                return Err(PyValueError::new_err(format!(
                    "mask shape ({}, {}) does not match grid ({height}, {width})",
                    ms[0], ms[1]
                )));
            }
            Some(if let Ok(s) = m.as_slice() {
                s.to_vec()
            } else {
                m.as_array().iter().copied().collect()
            })
        }
        None => None,
    };

    let data_vec: Vec<f64> = if let Ok(s) = data.as_slice() {
        s.to_vec()
    } else {
        data.as_array().iter().copied().collect()
    };

    let (hierarchy, pixel_to_node) = py
        .detach(move || {
            let (n_valid, u, v, p2n) =
                grid_2d_edges(height, width, connectivity, mask_vec.as_deref())?;
            let x_valid = gather_masked_rows(data_vec, &p2n, n_valid, dims);
            let hier = fit_graph(n_valid, &x_valid, &u, &v, &model, &cfg)?;
            Ok::<_, String>((hier, p2n))
        })
        .map_err(PyValueError::new_err)?;

    let p2n_arr = PyArray1::from_vec(py, pixel_to_node)
        .reshape([height, width])?
        .unbind();
    Ok((PyHierarchy { inner: hierarchy }, p2n_arr))
}

#[pyfunction]
#[pyo3(signature = (data, mask, connectivity, model_spec, alpha=1.0, mode="rosecut", threshold=None, n_jobs=None))]
#[allow(clippy::too_many_arguments)]
fn fit_grid_3d_py<'py>(
    py: Python<'py>,
    data: PyReadonlyArray4<'py, f64>,
    mask: Option<PyReadonlyArray3<'py, bool>>,
    connectivity: u8,
    model_spec: &Bound<'py, PyDict>,
    alpha: f64,
    mode: &str,
    threshold: Option<f64>,
    n_jobs: Option<usize>,
) -> PyResult<(PyHierarchy, Py<PyArray3<i32>>)> {
    let shape = data.shape();
    let (depth, height, width, dims) = (shape[0], shape[1], shape[2], shape[3]);
    let model = parse_model_kind(model_spec)?;
    if model.dims() != dims {
        return Err(PyValueError::new_err(format!(
            "grid channel count ({dims}) does not match model dims ({})",
            model.dims()
        )));
    }
    let build_mode = parse_mode(mode)?;
    let cfg = FitConfig {
        alpha,
        mode: build_mode,
        threshold: resolve_threshold(build_mode, threshold),
        n_threads: n_jobs,
    };

    let mask_vec: Option<Vec<bool>> = match mask {
        Some(m) => {
            let ms = m.shape();
            if ms[0] != depth || ms[1] != height || ms[2] != width {
                return Err(PyValueError::new_err(format!(
                    "mask shape ({}, {}, {}) does not match grid ({depth}, {height}, {width})",
                    ms[0], ms[1], ms[2]
                )));
            }
            Some(if let Ok(s) = m.as_slice() {
                s.to_vec()
            } else {
                m.as_array().iter().copied().collect()
            })
        }
        None => None,
    };

    let data_vec: Vec<f64> = if let Ok(s) = data.as_slice() {
        s.to_vec()
    } else {
        data.as_array().iter().copied().collect()
    };

    let (hierarchy, voxel_to_node) = py
        .detach(move || {
            let (n_valid, u, v, v2n) =
                grid_3d_edges(depth, height, width, connectivity, mask_vec.as_deref())?;
            let x_valid = gather_masked_rows(data_vec, &v2n, n_valid, dims);
            let hier = fit_graph(n_valid, &x_valid, &u, &v, &model, &cfg)?;
            Ok::<_, String>((hier, v2n))
        })
        .map_err(PyValueError::new_err)?;

    let v2n_arr = PyArray1::from_vec(py, voxel_to_node)
        .reshape([depth, height, width])?
        .unbind();
    Ok((PyHierarchy { inner: hierarchy }, v2n_arr))
}

type PyGrid2DEdges = (
    usize,
    Py<PyArray1<u32>>,
    Py<PyArray1<u32>>,
    Py<PyArray2<i32>>,
);
type PyGrid3DEdges = (
    usize,
    Py<PyArray1<u32>>,
    Py<PyArray1<u32>>,
    Py<PyArray3<i32>>,
);

#[pyfunction]
#[pyo3(signature = (height, width, connectivity=4, mask=None))]
fn grid_edges_2d_py<'py>(
    py: Python<'py>,
    height: usize,
    width: usize,
    connectivity: u8,
    mask: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<PyGrid2DEdges> {
    let mask_vec: Option<Vec<bool>> = match mask {
        Some(m) => {
            let ms = m.shape();
            if ms[0] != height || ms[1] != width {
                return Err(PyValueError::new_err(format!(
                    "mask shape ({}, {}) does not match ({height}, {width})",
                    ms[0], ms[1]
                )));
            }
            Some(if let Ok(s) = m.as_slice() {
                s.to_vec()
            } else {
                m.as_array().iter().copied().collect()
            })
        }
        None => None,
    };
    let (n_valid, u, v, p2n) = grid_2d_edges(height, width, connectivity, mask_vec.as_deref())
        .map_err(PyValueError::new_err)?;
    let p2n_arr = PyArray1::from_vec(py, p2n)
        .reshape([height, width])?
        .unbind();
    Ok((
        n_valid,
        u.into_pyarray(py).unbind(),
        v.into_pyarray(py).unbind(),
        p2n_arr,
    ))
}

#[pyfunction]
#[pyo3(signature = (depth, height, width, connectivity=6, mask=None))]
fn grid_edges_3d_py<'py>(
    py: Python<'py>,
    depth: usize,
    height: usize,
    width: usize,
    connectivity: u8,
    mask: Option<PyReadonlyArray3<'py, bool>>,
) -> PyResult<PyGrid3DEdges> {
    let mask_vec: Option<Vec<bool>> = match mask {
        Some(m) => {
            let ms = m.shape();
            if ms[0] != depth || ms[1] != height || ms[2] != width {
                return Err(PyValueError::new_err(format!(
                    "mask shape ({}, {}, {}) does not match ({depth}, {height}, {width})",
                    ms[0], ms[1], ms[2]
                )));
            }
            Some(if let Ok(s) = m.as_slice() {
                s.to_vec()
            } else {
                m.as_array().iter().copied().collect()
            })
        }
        None => None,
    };
    let (n_valid, u, v, v2n) =
        grid_3d_edges(depth, height, width, connectivity, mask_vec.as_deref())
            .map_err(PyValueError::new_err)?;
    let v2n_arr = PyArray1::from_vec(py, v2n)
        .reshape([depth, height, width])?
        .unbind();
    Ok((
        n_valid,
        u.into_pyarray(py).unbind(),
        v.into_pyarray(py).unbind(),
        v2n_arr,
    ))
}

fn gather_masked_rows(data: Vec<f64>, index_map: &[i32], n_valid: usize, dims: usize) -> Vec<f64> {
    if n_valid == index_map.len() {
        return data;
    }
    let mut out = Vec::with_capacity(n_valid * dims);
    for (idx, &mapped) in index_map.iter().enumerate() {
        if mapped >= 0 {
            out.extend_from_slice(&data[idx * dims..(idx + 1) * dims]);
        }
    }
    out
}

#[pymodule]
fn _rosecut(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHierarchy>()?;
    m.add_function(wrap_pyfunction!(fit_graph_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_grid_2d_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_grid_3d_py, m)?)?;
    m.add_function(wrap_pyfunction!(grid_edges_2d_py, m)?)?;
    m.add_function(wrap_pyfunction!(grid_edges_3d_py, m)?)?;
    Ok(())
}
