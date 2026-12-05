//! Conjugate Bayesian likelihood models with additive sufficient statistics.

use std::f64::consts::PI;

use crate::math::lgamma;

/// Isotropic Gaussian conjugate model with known noise variance `sigma^2`
/// and prior mean `N(prior_mean, prior_variance * I)`.
///
/// Sufficient statistics per cluster (`stride = dims + 1`):
/// `[s_0, ..., s_{d-1}, norm_sq]` where `s_j = sum(x_ij - mu0_j)` and `norm_sq = sum_j s_j^2`.
#[derive(Clone, Debug)]
pub struct GaussianModel {
    pub dims: usize,
    pub variance: f64,
    pub prior_variance: f64,
    pub prior_mean: Vec<f64>,
    kappa: f64,
}

impl GaussianModel {
    pub fn new(
        dims: usize,
        variance: f64,
        prior_variance: f64,
        prior_mean: Option<Vec<f64>>,
    ) -> Result<Self, String> {
        if dims == 0 {
            return Err("feature dimension must be >= 1".to_string());
        }
        if !variance.is_finite() || variance <= 0.0 {
            return Err(format!("variance must be finite and > 0 (got {variance})"));
        }
        if !prior_variance.is_finite() || prior_variance <= 0.0 {
            return Err(format!(
                "prior_variance must be finite and > 0 (got {prior_variance})"
            ));
        }
        let mean = match prior_mean {
            Some(m) => {
                if m.len() != dims {
                    return Err(format!(
                        "prior_mean length ({}) must match dims ({dims})",
                        m.len()
                    ));
                }
                if m.iter().any(|x| !x.is_finite()) {
                    return Err("prior_mean contains non-finite values".to_string());
                }
                m
            }
            None => vec![0.0; dims],
        };
        Ok(Self {
            dims,
            variance,
            prior_variance,
            prior_mean: mean,
            kappa: variance / prior_variance,
        })
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.dims + 1
    }

    #[inline]
    pub fn init_leaf(&self, row: &[f64], out: &mut [f64]) {
        let mut norm_sq = 0.0;
        for j in 0..self.dims {
            let v = row[j] - self.prior_mean[j];
            out[j] = v;
            norm_sq += v * v;
        }
        out[self.dims] = norm_sq;
    }

    #[inline]
    pub fn finalize_merged(&self, out: &mut [f64]) {
        let mut norm_sq = 0.0;
        for &v in &out[..self.dims] {
            norm_sq += v * v;
        }
        out[self.dims] = norm_sq;
    }

    #[inline]
    pub fn log_marginal(&self, n: u64, stats: &[f64]) -> f64 {
        let nf = n as f64;
        let d = self.dims as f64;
        -0.5 * d * (nf / self.kappa).ln_1p()
            + stats[self.dims] / (2.0 * self.variance * (nf + self.kappa))
    }

    #[inline]
    pub fn pair_log_marginal(&self, n_a: u64, a: &[f64], n_b: u64, b: &[f64]) -> f64 {
        let mut dot = 0.0;
        for j in 0..self.dims {
            dot += a[j] * b[j];
        }
        let norm_sq = (a[self.dims] + b[self.dims] + 2.0 * dot).max(0.0);
        let nf = (n_a + n_b) as f64;
        let d = self.dims as f64;
        -0.5 * d * (nf / self.kappa).ln_1p() + norm_sq / (2.0 * self.variance * (nf + self.kappa))
    }

    /// Exact per-leaf constant dropped during inner clustering for numerical precision.
    #[inline]
    pub fn leaf_log_const(&self, row: &[f64]) -> f64 {
        let mut norm_sq = 0.0;
        for j in 0..self.dims {
            let v = row[j] - self.prior_mean[j];
            norm_sq += v * v;
        }
        -0.5 * (self.dims as f64) * (2.0 * PI * self.variance).ln()
            - norm_sq / (2.0 * self.variance)
    }
}

/// Diagonal Normal-Inverse-Gamma conjugate model with unknown per-feature mean and variance.
///
/// Prior per feature `j`: `sigma_j^2 ~ InvGamma(a0, b0_j)` and `mu_j | sigma_j^2 ~ N(mu0_j, sigma_j^2 / kappa0)`.
///
/// Sufficient statistics (`stride = 2 * dims`):
/// `[s_0, ..., s_{d-1}, q_0, ..., q_{d-1}]` where `s_j = sum(x_ij - mu0_j)` and `q_j = sum((x_ij - mu0_j)^2)`.
#[derive(Clone, Debug)]
pub struct NigModel {
    pub dims: usize,
    pub kappa0: f64,
    pub a0: f64,
    pub b0: Vec<f64>,
    pub prior_mean: Vec<f64>,
    const_term: f64,
}

impl NigModel {
    pub fn new(
        dims: usize,
        kappa0: f64,
        a0: f64,
        b0: Vec<f64>,
        prior_mean: Option<Vec<f64>>,
    ) -> Result<Self, String> {
        if dims == 0 {
            return Err("feature dimension must be >= 1".to_string());
        }
        if !kappa0.is_finite() || kappa0 <= 0.0 {
            return Err(format!("kappa0 must be finite and > 0 (got {kappa0})"));
        }
        if !a0.is_finite() || a0 <= 0.0 {
            return Err(format!("a0 must be finite and > 0 (got {a0})"));
        }
        if b0.len() != dims {
            return Err(format!("b0 length ({}) must match dims ({dims})", b0.len()));
        }
        if b0.iter().any(|&b| !b.is_finite() || b <= 0.0) {
            return Err("all b0 entries must be finite and > 0".to_string());
        }
        let mean = match prior_mean {
            Some(m) => {
                if m.len() != dims {
                    return Err(format!(
                        "prior_mean length ({}) must match dims ({dims})",
                        m.len()
                    ));
                }
                if m.iter().any(|x| !x.is_finite()) {
                    return Err("prior_mean contains non-finite values".to_string());
                }
                m
            }
            None => vec![0.0; dims],
        };
        let lgamma_a0 = lgamma(a0);
        let const_term = -(dims as f64) * lgamma_a0 + b0.iter().map(|&b| a0 * b.ln()).sum::<f64>();
        Ok(Self {
            dims,
            kappa0,
            a0,
            b0,
            prior_mean: mean,
            const_term,
        })
    }

    #[inline]
    pub fn stride(&self) -> usize {
        2 * self.dims
    }

    #[inline]
    pub fn init_leaf(&self, row: &[f64], out: &mut [f64]) {
        let d = self.dims;
        for j in 0..d {
            let v = row[j] - self.prior_mean[j];
            out[j] = v;
            out[d + j] = v * v;
        }
    }

    #[inline]
    pub fn log_marginal(&self, n: u64, stats: &[f64]) -> f64 {
        let nf = n as f64;
        let d = self.dims;
        let an = self.a0 + 0.5 * nf;
        let kappa_n = self.kappa0 + nf;
        let common =
            (d as f64) * (lgamma(an) + 0.5 * (self.kappa0 / kappa_n).ln()) + self.const_term;

        let mut sum_log_bn = 0.0;
        for j in 0..d {
            let s = stats[j];
            let q = stats[d + j];
            let ss = (q - (s * s) / kappa_n).max(0.0);
            let bn = self.b0[j] + 0.5 * ss;
            sum_log_bn += bn.ln();
        }
        common - an * sum_log_bn
    }

    #[inline]
    pub fn pair_log_marginal(&self, n_a: u64, a: &[f64], n_b: u64, b: &[f64]) -> f64 {
        let nf = (n_a + n_b) as f64;
        let d = self.dims;
        let an = self.a0 + 0.5 * nf;
        let kappa_n = self.kappa0 + nf;
        let common =
            (d as f64) * (lgamma(an) + 0.5 * (self.kappa0 / kappa_n).ln()) + self.const_term;

        let mut sum_log_bn = 0.0;
        for j in 0..d {
            let s = a[j] + b[j];
            let q = a[d + j] + b[d + j];
            let ss = (q - (s * s) / kappa_n).max(0.0);
            let bn = self.b0[j] + 0.5 * ss;
            sum_log_bn += bn.ln();
        }
        common - an * sum_log_bn
    }

    /// Exact per-leaf constant dropped during inner clustering for numerical precision.
    #[inline]
    pub fn leaf_log_const(&self, _row: &[f64]) -> f64 {
        -0.5 * (self.dims as f64) * (2.0 * PI).ln()
    }
}

/// Dirichlet-Multinomial conjugate model for non-negative count or histogram vectors.
///
/// Sufficient statistics (`stride = dims + 1`):
/// `[s_0, ..., s_{d-1}, total_count]` where `s_j = sum x_ij` and `total_count = sum_j s_j`.
#[derive(Clone, Debug)]
pub struct DirichletMultinomialModel {
    pub dims: usize,
    pub concentration: Vec<f64>,
    beta0: f64,
    lgamma_beta0: f64,
    lgamma_beta: Vec<f64>,
}

impl DirichletMultinomialModel {
    pub fn new(dims: usize, concentration: Vec<f64>) -> Result<Self, String> {
        if dims == 0 {
            return Err("feature dimension must be >= 1".to_string());
        }
        if concentration.len() != dims {
            return Err(format!(
                "concentration length ({}) must match dims ({dims})",
                concentration.len()
            ));
        }
        if concentration.iter().any(|&c| !c.is_finite() || c <= 0.0) {
            return Err("all Dirichlet concentration entries must be finite and > 0".to_string());
        }
        let beta0: f64 = concentration.iter().sum();
        let lgamma_beta = concentration.iter().map(|&c| lgamma(c)).collect();
        Ok(Self {
            dims,
            concentration,
            beta0,
            lgamma_beta0: lgamma(beta0),
            lgamma_beta,
        })
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.dims + 1
    }

    #[inline]
    pub fn init_leaf(&self, row: &[f64], out: &mut [f64]) {
        let mut total = 0.0;
        for j in 0..self.dims {
            let v = row[j];
            out[j] = v;
            total += v;
        }
        out[self.dims] = total;
    }

    #[inline]
    pub fn log_marginal(&self, _n: u64, stats: &[f64]) -> f64 {
        let mut acc = self.lgamma_beta0 - lgamma(self.beta0 + stats[self.dims]);
        for j in 0..self.dims {
            let s = stats[j];
            if s > 0.0 {
                acc += lgamma(self.concentration[j] + s) - self.lgamma_beta[j];
            }
        }
        acc
    }

    #[inline]
    pub fn pair_log_marginal(&self, _n_a: u64, a: &[f64], _n_b: u64, b: &[f64]) -> f64 {
        let mut acc = self.lgamma_beta0 - lgamma(self.beta0 + a[self.dims] + b[self.dims]);
        for j in 0..self.dims {
            let s = a[j] + b[j];
            if s > 0.0 {
                acc += lgamma(self.concentration[j] + s) - self.lgamma_beta[j];
            }
        }
        acc
    }

    /// Exact per-leaf multinomial combinatorial constant dropped during inner clustering.
    #[inline]
    pub fn leaf_log_const(&self, row: &[f64]) -> f64 {
        let mut total = 0.0;
        let mut sum_lgamma = 0.0;
        for &v in &row[..self.dims] {
            total += v;
            sum_lgamma += lgamma(v + 1.0);
        }
        lgamma(total + 1.0) - sum_lgamma
    }
}

/// Beta-Bernoulli conjugate model for binary `{0, 1}` (or `[0, 1]`) features.
///
/// Sufficient statistics (`stride = dims`): `[s_0, ..., s_{d-1}]` where `s_j = sum x_ij`.
#[derive(Clone, Debug)]
pub struct BetaBernoulliModel {
    pub dims: usize,
    pub a0: Vec<f64>,
    pub b0: Vec<f64>,
    const_terms: Vec<f64>,
}

impl BetaBernoulliModel {
    pub fn new(dims: usize, a0: Vec<f64>, b0: Vec<f64>) -> Result<Self, String> {
        if dims == 0 {
            return Err("feature dimension must be >= 1".to_string());
        }
        if a0.len() != dims || b0.len() != dims {
            return Err(format!(
                "a0 ({}) and b0 ({}) lengths must match dims ({dims})",
                a0.len(),
                b0.len()
            ));
        }
        if a0
            .iter()
            .chain(b0.iter())
            .any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err("all Beta prior parameters must be finite and > 0".to_string());
        }
        let const_terms = (0..dims)
            .map(|j| lgamma(a0[j] + b0[j]) - lgamma(a0[j]) - lgamma(b0[j]))
            .collect();
        Ok(Self {
            dims,
            a0,
            b0,
            const_terms,
        })
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.dims
    }

    #[inline]
    pub fn init_leaf(&self, row: &[f64], out: &mut [f64]) {
        out[..self.dims].copy_from_slice(&row[..self.dims]);
    }

    #[inline]
    pub fn log_marginal(&self, n: u64, stats: &[f64]) -> f64 {
        let nf = n as f64;
        let mut acc = 0.0;
        for j in 0..self.dims {
            let s = stats[j];
            let f = (nf - s).max(0.0);
            let ab = self.a0[j] + self.b0[j];
            acc += lgamma(self.a0[j] + s) + lgamma(self.b0[j] + f) - lgamma(ab + nf)
                + self.const_terms[j];
        }
        acc
    }

    #[inline]
    pub fn pair_log_marginal(&self, n_a: u64, a: &[f64], n_b: u64, b: &[f64]) -> f64 {
        let nf = (n_a + n_b) as f64;
        let mut acc = 0.0;
        for j in 0..self.dims {
            let s = a[j] + b[j];
            let f = (nf - s).max(0.0);
            let ab = self.a0[j] + self.b0[j];
            acc += lgamma(self.a0[j] + s) + lgamma(self.b0[j] + f) - lgamma(ab + nf)
                + self.const_terms[j];
        }
        acc
    }

    /// Exact per-leaf constant (zero for Beta-Bernoulli).
    #[inline]
    pub fn leaf_log_const(&self, _row: &[f64]) -> f64 {
        0.0
    }
}

/// Non-recursive block model used inside [`CompositeModel`].
#[derive(Clone, Debug)]
pub enum BaseModel {
    Gaussian(GaussianModel),
    Nig(NigModel),
    DirichletMultinomial(DirichletMultinomialModel),
    BetaBernoulli(BetaBernoulliModel),
}

impl BaseModel {
    #[inline]
    pub fn dims(&self) -> usize {
        match self {
            Self::Gaussian(m) => m.dims,
            Self::Nig(m) => m.dims,
            Self::DirichletMultinomial(m) => m.dims,
            Self::BetaBernoulli(m) => m.dims,
        }
    }

    #[inline]
    pub fn stride(&self) -> usize {
        match self {
            Self::Gaussian(m) => m.stride(),
            Self::Nig(m) => m.stride(),
            Self::DirichletMultinomial(m) => m.stride(),
            Self::BetaBernoulli(m) => m.stride(),
        }
    }

    #[inline]
    pub fn init_leaf(&self, row: &[f64], out: &mut [f64]) {
        match self {
            Self::Gaussian(m) => m.init_leaf(row, out),
            Self::Nig(m) => m.init_leaf(row, out),
            Self::DirichletMultinomial(m) => m.init_leaf(row, out),
            Self::BetaBernoulli(m) => m.init_leaf(row, out),
        }
    }

    #[inline]
    pub fn finalize_merged(&self, out: &mut [f64]) {
        if let Self::Gaussian(m) = self {
            m.finalize_merged(out);
        }
    }

    #[inline]
    pub fn log_marginal(&self, n: u64, stats: &[f64]) -> f64 {
        match self {
            Self::Gaussian(m) => m.log_marginal(n, stats),
            Self::Nig(m) => m.log_marginal(n, stats),
            Self::DirichletMultinomial(m) => m.log_marginal(n, stats),
            Self::BetaBernoulli(m) => m.log_marginal(n, stats),
        }
    }

    #[inline]
    pub fn pair_log_marginal(&self, n_a: u64, a: &[f64], n_b: u64, b: &[f64]) -> f64 {
        match self {
            Self::Gaussian(m) => m.pair_log_marginal(n_a, a, n_b, b),
            Self::Nig(m) => m.pair_log_marginal(n_a, a, n_b, b),
            Self::DirichletMultinomial(m) => m.pair_log_marginal(n_a, a, n_b, b),
            Self::BetaBernoulli(m) => m.pair_log_marginal(n_a, a, n_b, b),
        }
    }

    #[inline]
    pub fn leaf_log_const(&self, row: &[f64]) -> f64 {
        match self {
            Self::Gaussian(m) => m.leaf_log_const(row),
            Self::Nig(m) => m.leaf_log_const(row),
            Self::DirichletMultinomial(m) => m.leaf_log_const(row),
            Self::BetaBernoulli(m) => m.leaf_log_const(row),
        }
    }

    pub fn validate_row(&self, row: &[f64]) -> Result<(), String> {
        for &val in row {
            if !val.is_finite() {
                return Err("input features contain NaN or infinite values".to_string());
            }
            match self {
                Self::DirichletMultinomial(_) if val < 0.0 => {
                    return Err(format!(
                        "DirichletMultinomial requires non-negative counts (got {val})"
                    ));
                }
                Self::BetaBernoulli(_) if !(0.0..=1.0).contains(&val) => {
                    return Err(format!(
                        "BetaBernoulli requires features in [0, 1] (got {val})"
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// One feature block inside a [`CompositeModel`].
#[derive(Clone, Debug)]
pub struct CompositeBlock {
    pub col_start: usize,
    pub col_end: usize,
    pub stat_offset: usize,
    pub stat_len: usize,
    pub model: BaseModel,
}

/// Product of independent conjugate models over disjoint column blocks.
#[derive(Clone, Debug)]
pub struct CompositeModel {
    pub total_dims: usize,
    pub total_stride: usize,
    pub blocks: Vec<CompositeBlock>,
}

impl CompositeModel {
    pub fn new(total_dims: usize, specs: Vec<(usize, usize, BaseModel)>) -> Result<Self, String> {
        if specs.is_empty() {
            return Err("CompositeModel requires at least one feature block".to_string());
        }
        let mut blocks = Vec::with_capacity(specs.len());
        let mut seen = vec![false; total_dims];
        let mut stat_offset = 0usize;
        for (col_start, col_end, model) in specs {
            if col_start >= col_end || col_end > total_dims {
                return Err(format!(
                    "invalid column slice [{col_start}, {col_end}) for total_dims={total_dims}"
                ));
            }
            if col_end - col_start != model.dims() {
                return Err(format!(
                    "slice length {} does not match block model dims {}",
                    col_end - col_start,
                    model.dims()
                ));
            }
            for (col, flag) in seen[col_start..col_end].iter_mut().enumerate() {
                if *flag {
                    return Err(format!(
                        "CompositeModel blocks overlap at column {}",
                        col_start + col
                    ));
                }
                *flag = true;
            }
            let stat_len = model.stride();
            blocks.push(CompositeBlock {
                col_start,
                col_end,
                stat_offset,
                stat_len,
                model,
            });
            stat_offset += stat_len;
        }
        Ok(Self {
            total_dims,
            total_stride: stat_offset,
            blocks,
        })
    }
}

/// Statically dispatched likelihood model evaluated by the clustering engine.
#[derive(Clone, Debug)]
pub enum ModelKind {
    Single(BaseModel),
    Composite(CompositeModel),
}

impl ModelKind {
    #[inline]
    pub fn dims(&self) -> usize {
        match self {
            Self::Single(m) => m.dims(),
            Self::Composite(c) => c.total_dims,
        }
    }

    #[inline]
    pub fn stride(&self) -> usize {
        match self {
            Self::Single(m) => m.stride(),
            Self::Composite(c) => c.total_stride,
        }
    }

    pub fn validate_features(&self, x: &[f64], n_nodes: usize) -> Result<(), String> {
        let dims = self.dims();
        if x.len() != n_nodes * dims {
            return Err(format!(
                "feature buffer length {} does not match {n_nodes} x {dims}",
                x.len()
            ));
        }
        match self {
            Self::Single(m) => {
                for row in x.chunks_exact(dims) {
                    m.validate_row(row)?;
                }
            }
            Self::Composite(c) => {
                for row in x.chunks_exact(dims) {
                    for b in &c.blocks {
                        b.model.validate_row(&row[b.col_start..b.col_end])?;
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn init_leaf(&self, row: &[f64], out: &mut [f64]) {
        match self {
            Self::Single(m) => m.init_leaf(row, out),
            Self::Composite(c) => {
                for b in &c.blocks {
                    b.model.init_leaf(
                        &row[b.col_start..b.col_end],
                        &mut out[b.stat_offset..b.stat_offset + b.stat_len],
                    );
                }
            }
        }
    }

    #[inline]
    pub fn finalize_merged(&self, out: &mut [f64]) {
        match self {
            Self::Single(m) => m.finalize_merged(out),
            Self::Composite(c) => {
                for b in &c.blocks {
                    b.model
                        .finalize_merged(&mut out[b.stat_offset..b.stat_offset + b.stat_len]);
                }
            }
        }
    }

    #[inline]
    pub fn log_marginal(&self, n: u64, stats: &[f64]) -> f64 {
        match self {
            Self::Single(m) => m.log_marginal(n, stats),
            Self::Composite(c) => c
                .blocks
                .iter()
                .map(|b| {
                    b.model
                        .log_marginal(n, &stats[b.stat_offset..b.stat_offset + b.stat_len])
                })
                .sum(),
        }
    }

    #[inline]
    pub fn pair_log_marginal(&self, n_a: u64, a: &[f64], n_b: u64, b: &[f64]) -> f64 {
        match self {
            Self::Single(m) => m.pair_log_marginal(n_a, a, n_b, b),
            Self::Composite(c) => c
                .blocks
                .iter()
                .map(|blk| {
                    blk.model.pair_log_marginal(
                        n_a,
                        &a[blk.stat_offset..blk.stat_offset + blk.stat_len],
                        n_b,
                        &b[blk.stat_offset..blk.stat_offset + blk.stat_len],
                    )
                })
                .sum(),
        }
    }

    /// Exact per-leaf normalizing constant summed across any composite blocks.
    #[inline]
    pub fn leaf_log_const(&self, row: &[f64]) -> f64 {
        match self {
            Self::Single(m) => m.leaf_log_const(row),
            Self::Composite(c) => c
                .blocks
                .iter()
                .map(|blk| blk.model.leaf_log_const(&row[blk.col_start..blk.col_end]))
                .sum(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_pair_matches_merged_marginal() {
        let model = GaussianModel::new(3, 1.5, 12.0, Some(vec![0.5, -1.0, 2.0])).unwrap();
        let x1 = [1.0, 0.0, 3.5];
        let x2 = [2.5, -2.0, 1.5];
        let mut s1 = vec![0.0; model.stride()];
        let mut s2 = vec![0.0; model.stride()];
        model.init_leaf(&x1, &mut s1);
        model.init_leaf(&x2, &mut s2);

        let pair_lm = model.pair_log_marginal(1, &s1, 1, &s2);

        let mut merged = vec![0.0; model.stride()];
        for j in 0..model.dims {
            merged[j] = s1[j] + s2[j];
        }
        model.finalize_merged(&mut merged);
        let merged_lm = model.log_marginal(2, &merged);

        assert!((pair_lm - merged_lm).abs() < 1e-13);
    }

    #[test]
    fn nig_closed_form_matches_student_t_check() {
        // 1D NIG with kappa0=1, a0=1, b0=1, mu0=0 on x = [2.0]:
        // n=1: an = 1.5, kappa_n = 2, ss = 4 - 4/2 = 2, bn = 1 + 1 = 2
        // lm = lgamma(1.5) + 0.5*ln(0.5) - lgamma(1) + 1*ln(1) - 1.5*ln(2)
        let model = NigModel::new(1, 1.0, 1.0, vec![1.0], None).unwrap();
        let mut s = vec![0.0; model.stride()];
        model.init_leaf(&[2.0], &mut s);
        let expected = lgamma(1.5) + 0.5 * 0.5_f64.ln() - 1.5 * 2.0_f64.ln();
        assert!((model.log_marginal(1, &s) - expected).abs() < 1e-14);
    }

    #[test]
    fn dirichlet_multinomial_and_beta_bernoulli_pair_consistency() {
        let dm = DirichletMultinomialModel::new(3, vec![0.5, 0.5, 0.5]).unwrap();
        let mut a = vec![0.0; dm.stride()];
        let mut b = vec![0.0; dm.stride()];
        dm.init_leaf(&[3.0, 1.0, 0.0], &mut a);
        dm.init_leaf(&[2.0, 0.0, 4.0], &mut b);
        let mut m = vec![0.0; dm.stride()];
        for i in 0..dm.stride() {
            m[i] = a[i] + b[i];
        }
        assert!((dm.pair_log_marginal(1, &a, 1, &b) - dm.log_marginal(2, &m)).abs() < 1e-14);

        let bb = BetaBernoulliModel::new(2, vec![1.0, 2.0], vec![1.0, 2.0]).unwrap();
        let mut ba = vec![0.0; bb.stride()];
        let mut bc = vec![0.0; bb.stride()];
        bb.init_leaf(&[1.0, 0.0], &mut ba);
        bb.init_leaf(&[1.0, 1.0], &mut bc);
        let bm = [ba[0] + bc[0], ba[1] + bc[1]];
        assert!((bb.pair_log_marginal(1, &ba, 1, &bc) - bb.log_marginal(2, &bm)).abs() < 1e-14);
    }

    #[test]
    fn composite_rejects_overlapping_blocks() {
        let g1 = BaseModel::Gaussian(GaussianModel::new(2, 1.0, 1.0, None).unwrap());
        let g2 = BaseModel::Gaussian(GaussianModel::new(2, 1.0, 1.0, None).unwrap());
        assert!(CompositeModel::new(3, vec![(0, 2, g1), (1, 3, g2)]).is_err());
    }

    #[test]
    fn leaf_log_const_restores_exact_marginal_densities() {
        // 1. Gaussian single point: x ~ N(mu0, (variance + prior_variance) * I)
        let gm = GaussianModel::new(2, 1.5, 4.0, Some(vec![1.0, -2.0])).unwrap();
        let gx = [2.5, 0.5];
        let mut gs = vec![0.0; gm.stride()];
        gm.init_leaf(&gx, &mut gs);
        let total_var = 1.5 + 4.0;
        let d2 = (2.5 - 1.0_f64).powi(2) + (0.5 - (-2.0_f64)).powi(2);
        let expected_g = -(2.0 * PI * total_var).ln() - 0.5 * d2 / total_var;
        assert!((gm.leaf_log_const(&gx) + gm.log_marginal(1, &gs) - expected_g).abs() < 1e-13);

        // 2. NIG single point matches normalized Student-t density
        let nm = NigModel::new(1, 1.0, 1.0, vec![1.0], None).unwrap();
        let mut ns = vec![0.0; nm.stride()];
        nm.init_leaf(&[2.0], &mut ns);
        let expected_n =
            -0.5 * (2.0 * PI).ln() + lgamma(1.5) + 0.5 * 0.5_f64.ln() - 1.5 * 2.0_f64.ln();
        assert!((nm.leaf_log_const(&[2.0]) + nm.log_marginal(1, &ns) - expected_n).abs() < 1e-13);

        // 3. Dirichlet-Multinomial single point with Beta(1, 1) prior & x=[2, 1] -> p = 1/4
        let dm = DirichletMultinomialModel::new(2, vec![1.0, 1.0]).unwrap();
        let mut ds = vec![0.0; dm.stride()];
        dm.init_leaf(&[2.0, 1.0], &mut ds);
        let expected_dm = (0.25_f64).ln();
        assert!(
            (dm.leaf_log_const(&[2.0, 1.0]) + dm.log_marginal(1, &ds) - expected_dm).abs() < 1e-14
        );
    }
}
