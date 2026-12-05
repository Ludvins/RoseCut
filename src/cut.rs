//! O(N) optimal dynamic-programming tree cuts and concentration sweeps.

use crate::engine::HierarchyData;
use crate::math::log_crp_norm;

/// Result of cutting a saved hierarchy at a given concentration `alpha`.
#[derive(Clone, Debug)]
pub struct CutOutput {
    pub labels: Vec<i32>,
    pub n_clusters: usize,
    pub log_score: f64,
    pub alpha: f64,
    pub log_alpha: f64,
}

/// Summary row produced along a concentration sweep (`cut_path`).
#[derive(Clone, Debug)]
pub struct CutSummary {
    pub alpha: f64,
    pub log_alpha: f64,
    pub n_clusters: usize,
    pub log_score: f64,
}

/// Evaluates the exact optimal cut of `hierarchy` at concentration `alpha`.
///
/// Runs in `O(N)` time using a single bottom-up pass over topological `levels`
/// and a single top-down pass propagating winning ancestors to the leaves.
pub fn best_cut(hierarchy: &HierarchyData, alpha: f64, relabel: bool) -> Result<CutOutput, String> {
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(format!("alpha must be finite and > 0 (got {alpha})"));
    }
    Ok(best_cut_log_alpha_unchecked(hierarchy, alpha.ln(), relabel))
}

/// Evaluates the exact optimal cut at `log_alpha` without checking `alpha > 0` underflow.
pub fn best_cut_log_alpha(
    hierarchy: &HierarchyData,
    log_alpha: f64,
    relabel: bool,
) -> Result<CutOutput, String> {
    if !log_alpha.is_finite() {
        return Err(format!("log_alpha must be finite (got {log_alpha})"));
    }
    Ok(best_cut_log_alpha_unchecked(hierarchy, log_alpha, relabel))
}

fn best_cut_log_alpha_unchecked(
    hierarchy: &HierarchyData,
    log_alpha: f64,
    relabel: bool,
) -> CutOutput {
    let n_leaves = hierarchy.n_leaves;
    let n_nodes = hierarchy.parents.len();
    let delta = log_alpha - hierarchy.alpha_build.ln();

    let mut keep = vec![false; n_nodes];
    let mut best_score = vec![0.0_f64; n_nodes];
    let mut child_sum = vec![0.0_f64; n_nodes];

    // Leaves are always keepable base partitions (children = empty).
    for i in 0..n_leaves {
        let u = hierarchy.weights[i] + delta;
        keep[i] = true;
        best_score[i] = u;
        let p = hierarchy.parents[i];
        if p >= 0 {
            child_sum[p as usize] += u;
        }
    }

    // Internal levels are stored in strict bottom-up construction order.
    for &(start, end) in &hierarchy.levels {
        for id in start..end {
            let u = hierarchy.weights[id] + delta;
            let v = child_sum[id];
            // Ties favor keeping the parent (matching Algorithm 3).
            let take_parent = u >= v;
            keep[id] = take_parent;
            let val = if take_parent { u } else { v };
            best_score[id] = val;
            let p = hierarchy.parents[id];
            if p >= 0 {
                child_sum[p as usize] += val;
            }
        }
    }

    let mut log_score = 0.0;
    let mut owner = vec![-1i32; n_nodes];

    // Roots have `parents[id] < 0`. Propagate highest kept ancestor downward.
    for id in (0..n_nodes).rev() {
        let p = hierarchy.parents[id];
        if p < 0 {
            log_score += best_score[id];
        }
        let inherited = if p >= 0 { owner[p as usize] } else { -1 };
        owner[id] = if inherited >= 0 {
            inherited
        } else if keep[id] {
            id as i32
        } else {
            -1
        };
    }

    let mut labels = owner[..n_leaves].to_vec();
    let n_clusters = if relabel {
        relabel_contiguous(&mut labels, n_nodes)
    } else {
        count_distinct(&labels, n_nodes)
    };

    let exact_log_score = log_score + hierarchy.log_leaf_const - log_crp_norm(n_leaves, log_alpha);

    CutOutput {
        labels,
        n_clusters,
        log_score: exact_log_score,
        alpha: log_alpha.exp(),
        log_alpha,
    }
}

/// Finds a concentration `log_alpha` whose optimal cut matches `target_k` as closely as possible.
///
/// Uses exponential bracketing from `alpha_build` followed by up to 55 bisection steps.
pub fn cut_k(
    hierarchy: &HierarchyData,
    target_k: usize,
    relabel: bool,
) -> Result<CutOutput, String> {
    if hierarchy.n_leaves == 0 {
        return Ok(CutOutput {
            labels: Vec::new(),
            n_clusters: 0,
            log_score: 0.0,
            alpha: hierarchy.alpha_build,
            log_alpha: hierarchy.alpha_build.ln(),
        });
    }
    if target_k == 0 {
        return Err("target_k must be >= 1".to_string());
    }

    let min_k = hierarchy.n_roots();
    let max_k = hierarchy.n_leaves;
    let target = target_k.clamp(min_k, max_k);

    let base_la = hierarchy.alpha_build.ln();
    let base_cut = best_cut_log_alpha_unchecked(hierarchy, base_la, relabel);
    if base_cut.n_clusters == target {
        return Ok(base_cut);
    }

    let mut best_la = base_la;
    let mut best_diff = base_cut.n_clusters.abs_diff(target);

    let (mut low_la, mut high_la) = if base_cut.n_clusters > target {
        // Need fewer clusters -> decrease log_alpha.
        let mut step = 1.0_f64;
        let mut lo = base_la - step;
        let hi = base_la;
        for _ in 0..60 {
            let k = count_clusters_at(hierarchy, lo);
            let diff = k.abs_diff(target);
            if diff < best_diff {
                best_diff = diff;
                best_la = lo;
            }
            if k <= target {
                break;
            }
            step *= 2.0;
            lo = base_la - step;
            if lo < -1e12 {
                break;
            }
        }
        (lo, hi)
    } else {
        // Need more clusters -> increase log_alpha.
        let lo = base_la;
        let mut step = 1.0_f64;
        let mut hi = base_la + step;
        for _ in 0..60 {
            let k = count_clusters_at(hierarchy, hi);
            let diff = k.abs_diff(target);
            if diff < best_diff {
                best_diff = diff;
                best_la = hi;
            }
            if k >= target {
                break;
            }
            step *= 2.0;
            hi = base_la + step;
            if hi > 1e12 {
                break;
            }
        }
        (lo, hi)
    };

    if best_diff > 0 {
        for _ in 0..55 {
            let mid = 0.5 * (low_la + high_la);
            let k = count_clusters_at(hierarchy, mid);
            let diff = k.abs_diff(target);
            if diff < best_diff {
                best_diff = diff;
                best_la = mid;
            }
            if k == target {
                best_la = mid;
                break;
            } else if k < target {
                low_la = mid;
            } else {
                high_la = mid;
            }
        }
    }

    Ok(best_cut_log_alpha_unchecked(hierarchy, best_la, relabel))
}

/// Evaluates optimal cuts across a range of concentrations.
pub fn cut_path(
    hierarchy: &HierarchyData,
    log_alphas: Option<&[f64]>,
    n_steps: usize,
) -> Result<Vec<CutSummary>, String> {
    if let Some(grid) = log_alphas {
        if let Some(&bad) = grid.iter().find(|v| !v.is_finite()) {
            return Err(format!("log_alphas contains non-finite value ({bad})"));
        }
        return Ok(grid
            .iter()
            .map(|&la| {
                let c = best_cut_log_alpha_unchecked(hierarchy, la, false);
                CutSummary {
                    alpha: c.alpha,
                    log_alpha: la,
                    n_clusters: c.n_clusters,
                    log_score: c.log_score,
                }
            })
            .collect());
    }

    if n_steps == 0 {
        return Err("n_steps must be >= 1".to_string());
    }
    if hierarchy.n_leaves <= 1 {
        let la = hierarchy.alpha_build.ln();
        let c = best_cut_log_alpha_unchecked(hierarchy, la, false);
        return Ok(vec![CutSummary {
            alpha: c.alpha,
            log_alpha: la,
            n_clusters: c.n_clusters,
            log_score: c.log_score,
        }]);
    }

    let min_k = hierarchy.n_roots();
    let max_k = hierarchy.n_leaves;
    let base_la = hierarchy.alpha_build.ln();

    let mut lo = base_la;
    let mut step = 1.0_f64;
    for _ in 0..60 {
        if count_clusters_at(hierarchy, lo) <= min_k {
            break;
        }
        lo = base_la - step;
        step *= 2.0;
    }

    let mut hi = base_la;
    step = 1.0_f64;
    for _ in 0..60 {
        if count_clusters_at(hierarchy, hi) >= max_k {
            break;
        }
        hi = base_la + step;
        step *= 2.0;
    }

    // Tighten brackets so the sweep focuses on the active transition interval.
    let mut a = lo;
    let mut b = hi;
    for _ in 0..30 {
        let mid = 0.5 * (a + b);
        if count_clusters_at(hierarchy, mid) <= min_k {
            a = mid;
        } else {
            b = mid;
        }
    }
    let tight_lo = a;

    let mut hi_a = tight_lo;
    let mut hi_b = hi;
    for _ in 0..30 {
        let mid = 0.5 * (hi_a + hi_b);
        if count_clusters_at(hierarchy, mid) >= max_k {
            hi_b = mid;
        } else {
            hi_a = mid;
        }
    }
    let tight_hi = hi_b;

    if n_steps == 1 {
        let mid = 0.5 * (tight_lo + tight_hi);
        let c = best_cut_log_alpha_unchecked(hierarchy, mid, false);
        return Ok(vec![CutSummary {
            alpha: c.alpha,
            log_alpha: mid,
            n_clusters: c.n_clusters,
            log_score: c.log_score,
        }]);
    }

    let mut out = Vec::with_capacity(n_steps);
    for i in 0..n_steps {
        let t = i as f64 / (n_steps - 1) as f64;
        let la = tight_lo + t * (tight_hi - tight_lo);
        let c = best_cut_log_alpha_unchecked(hierarchy, la, false);
        out.push(CutSummary {
            alpha: c.alpha,
            log_alpha: la,
            n_clusters: c.n_clusters,
            log_score: c.log_score,
        });
    }
    Ok(out)
}

/// Fast cluster count evaluation at `log_alpha` without allocating output labels.
fn count_clusters_at(hierarchy: &HierarchyData, log_alpha: f64) -> usize {
    let n_leaves = hierarchy.n_leaves;
    let n_nodes = hierarchy.parents.len();
    let delta = log_alpha - hierarchy.alpha_build.ln();

    let mut child_sum = vec![0.0_f64; n_nodes];
    let mut units = vec![0usize; n_nodes];

    for i in 0..n_leaves {
        let u = hierarchy.weights[i] + delta;
        units[i] = 1;
        let p = hierarchy.parents[i];
        if p >= 0 {
            child_sum[p as usize] += u;
            units[p as usize] += 1;
        }
    }

    for &(start, end) in &hierarchy.levels {
        for id in start..end {
            let u = hierarchy.weights[id] + delta;
            let v = child_sum[id];
            let (val, cnt) = if u >= v { (u, 1) } else { (v, units[id]) };
            units[id] = cnt;
            let p = hierarchy.parents[id];
            if p >= 0 {
                child_sum[p as usize] += val;
                units[p as usize] += cnt;
            }
        }
    }

    let mut total = 0usize;
    for id in 0..n_nodes {
        if hierarchy.parents[id] < 0 {
            total += units[id];
        }
    }
    total
}

fn relabel_contiguous(labels: &mut [i32], n_nodes: usize) -> usize {
    let mut remap = vec![-1i32; n_nodes];
    let mut next = 0i32;
    for lab in labels.iter_mut() {
        let old = *lab as usize;
        let mapped = remap[old];
        if mapped >= 0 {
            *lab = mapped;
        } else {
            remap[old] = next;
            *lab = next;
            next += 1;
        }
    }
    next as usize
}

fn count_distinct(labels: &[i32], n_nodes: usize) -> usize {
    let mut seen = vec![false; n_nodes];
    let mut count = 0usize;
    for &lab in labels {
        let idx = lab as usize;
        if !seen[idx] {
            seen[idx] = true;
            count += 1;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{BuildMode, FitConfig, fit_graph};
    use crate::model::{BaseModel, GaussianModel, ModelKind};

    #[test]
    fn best_cut_log_alpha_handles_extreme_concentrations_without_underflow() {
        let model = ModelKind::Single(BaseModel::Gaussian(
            GaussianModel::new(1, 1.0, 144.0, None).unwrap(),
        ));
        let cfg = FitConfig {
            alpha: 1.0,
            mode: BuildMode::RoseCut,
            threshold: 0.0,
            n_threads: Some(1),
        };
        let h = fit_graph(
            4,
            &[-2.0, -2.0, 2.0, 2.0],
            &[0, 1, 2],
            &[1, 2, 3],
            &model,
            &cfg,
        )
        .unwrap();
        let out = best_cut_log_alpha(&h, -5000.0, true).unwrap();
        assert_eq!(out.n_clusters, 1);
        assert_eq!(out.log_alpha, -5000.0);
        assert_eq!(out.alpha, 0.0);
        assert!(out.log_score.is_finite());
        assert!(out.log_score < 0.0);
        assert!(best_cut_log_alpha(&h, f64::NAN, true).is_err());
        assert!(best_cut_log_alpha(&h, f64::INFINITY, true).is_err());
    }

    #[test]
    fn exact_log_score_prefers_true_gaussian_variance() {
        // Two well-separated 1D clusters at -3 and +3 with within-cluster variance 0.04.
        let x = [-3.2, -3.1, -3.0, -2.9, -2.8, 2.8, 2.9, 3.0, 3.1, 3.2];
        let u: Vec<u32> = (0..9).collect();
        let v: Vec<u32> = (1..10).collect();

        let score_for_var = |var: f64| -> (f64, usize) {
            let model = ModelKind::Single(BaseModel::Gaussian(
                GaussianModel::new(1, var, 25.0, None).unwrap(),
            ));
            let cfg = FitConfig {
                threshold: 0.5,
                ..Default::default()
            };
            let h = fit_graph(10, &x, &u, &v, &model, &cfg).unwrap();
            let c = best_cut(&h, 1.0, true).unwrap();
            (c.log_score, c.n_clusters)
        };

        let (s_true, k_true) = score_for_var(0.04);
        let (s_mid, k_mid) = score_for_var(1.0);
        let (s_wide, _) = score_for_var(10.0);
        assert_eq!(k_true, 2);
        assert_eq!(k_mid, 2);
        assert!(s_true > s_mid, "expected {s_true} > {s_mid}");
        assert!(s_mid > s_wide, "expected {s_mid} > {s_wide}");
    }
}
