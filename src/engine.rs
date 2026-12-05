//! Parallel Borůvka-style rose-tree contraction engine.

use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

use crate::graph::{build_csr_edges, canonicalize_edges, redirect_edges};
use crate::math::{lgamma, log_sum_exp, logit};
use crate::model::ModelKind;

/// Construction mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildMode {
    /// Parallel Borůvka-style rose-tree contraction until each connected component reaches one root.
    /// With `threshold == 0.0` (default), guarantees at most `ceil(log2(N))` contraction rounds.
    /// With `threshold > 0.0`, contracts edges with `r > threshold` first before completing
    /// unconditionally (`t = 0`) to one root per component.
    RoseCut,
    /// Serial global max-heap greedy BHC (`Algorithm 1`).
    GlobalGreedy,
}

/// Configuration for [`fit_graph`].
#[derive(Clone, Debug)]
pub struct FitConfig {
    pub alpha: f64,
    pub mode: BuildMode,
    pub threshold: f64,
    pub n_threads: Option<usize>,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            mode: BuildMode::RoseCut,
            threshold: 0.0,
            n_threads: None,
        }
    }
}

/// Diagnostic statistics from a hierarchy build.
#[derive(Clone, Debug, Default)]
pub struct BuildStats {
    pub n_rounds: usize,
    pub stage1_rounds: usize,
    pub edges_scored: usize,
    pub parents_built: usize,
}

/// Compact saved rose-tree hierarchy (no raw feature matrices retained).
#[derive(Clone, Debug)]
pub struct HierarchyData {
    pub n_leaves: usize,
    pub parents: Vec<i32>,
    pub weights: Vec<f64>,
    pub levels: Vec<(usize, usize)>,
    pub alpha_build: f64,
    pub log_leaf_const: f64,
    pub stats: BuildStats,
}

impl HierarchyData {
    /// Number of tree roots (`parents[id] < 0`).
    #[inline]
    pub fn n_roots(&self) -> usize {
        self.parents.iter().filter(|&&p| p < 0).count()
    }

    /// Total stored nodes (leaves + merged parents).
    #[inline]
    pub fn n_nodes(&self) -> usize {
        self.parents.len()
    }
}

/// Fits a parallel rose-tree hierarchy on an arbitrary undirected graph `(u, v)`.
pub fn fit_graph(
    n_nodes: usize,
    x: &[f64],
    u: &[u32],
    v: &[u32],
    model: &ModelKind,
    config: &FitConfig,
) -> Result<HierarchyData, String> {
    if !config.alpha.is_finite() || config.alpha <= 0.0 {
        return Err(format!(
            "alpha must be finite and > 0 (got {})",
            config.alpha
        ));
    }
    if !config.threshold.is_finite() || config.threshold < 0.0 || config.threshold >= 1.0 {
        return Err(format!(
            "threshold must be in [0, 1) (got {})",
            config.threshold
        ));
    }
    if let Some(t) = config.n_threads
        && t == 0
    {
        return Err("n_threads must be >= 1 or None".to_string());
    }
    if n_nodes > (i32::MAX as usize) / 2 {
        return Err(format!(
            "n_nodes ({n_nodes}) exceeds maximum supported size ({})",
            (i32::MAX as usize) / 2
        ));
    }

    model.validate_features(x, n_nodes)?;
    let (canon_u, canon_v) = canonicalize_edges(n_nodes, u, v)?;

    if config.mode == BuildMode::GlobalGreedy {
        return Ok(crate::global_greedy::fit_global_greedy(
            n_nodes, x, &canon_u, &canon_v, model, config,
        ));
    }

    if let Some(threads) = config.n_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| format!("failed to build rayon thread pool: {e}"))?;
        Ok(pool.install(|| fit_inner(n_nodes, x, canon_u, canon_v, model, config)))
    } else {
        Ok(fit_inner(n_nodes, x, canon_u, canon_v, model, config))
    }
}

fn fit_inner(
    n_nodes: usize,
    x: &[f64],
    mut u: Vec<u32>,
    mut v: Vec<u32>,
    model: &ModelKind,
    config: &FitConfig,
) -> HierarchyData {
    if n_nodes == 0 {
        return HierarchyData {
            n_leaves: 0,
            parents: Vec::new(),
            weights: Vec::new(),
            levels: Vec::new(),
            alpha_build: config.alpha,
            log_leaf_const: 0.0,
            stats: BuildStats::default(),
        };
    }

    let dims = model.dims();
    let stride = model.stride();
    let log_alpha = config.alpha.ln();

    // Retained tree arrays: exact capacity is at most 2 * n_nodes - 1 when all merges have >= 2 children.
    let capacity = 2 * n_nodes - 1;
    let mut parents = vec![-1i32; capacity];
    let mut weights = vec![0.0_f64; capacity];
    let mut levels: Vec<(usize, usize)> = Vec::new();
    let mut used = n_nodes;

    // Ping-pong frontier buffers.
    let mut stats_curr = vec![0.0_f64; n_nodes * stride];
    let mut counts_curr = vec![1u64; n_nodes];
    let mut evidence_curr = vec![0.0_f64; n_nodes];
    let mut active_curr: Vec<u32> = (0..n_nodes as u32).collect();

    // Parallel leaf initialization.
    let leaf_lgamma = lgamma(1.0);
    let mut leaf_consts = vec![0.0_f64; n_nodes];
    stats_curr
        .par_chunks_exact_mut(stride)
        .zip(weights[..n_nodes].par_iter_mut())
        .zip(evidence_curr.par_iter_mut())
        .zip(leaf_consts.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((stat_slot, w_slot), z_slot), const_slot))| {
            let row = &x[i * dims..(i + 1) * dims];
            model.init_leaf(row, stat_slot);
            let w = log_alpha + leaf_lgamma + model.log_marginal(1, stat_slot);
            *w_slot = w;
            *z_slot = w;
            *const_slot = model.leaf_log_const(row);
        });
    let log_leaf_const: f64 = leaf_consts.iter().sum();

    let mut active_cutoff = logit(config.threshold);
    let mut in_stage1 = active_cutoff > f64::NEG_INFINITY;
    let mut stats = BuildStats::default();

    // Compact out any isolated leaves before entering the contraction loop so `u/v` only reference
    // active vertices with degree >= 1.
    if !u.is_empty() {
        compact_isolated(
            &mut u,
            &mut v,
            &mut active_curr,
            &mut counts_curr,
            &mut evidence_curr,
            &mut stats_curr,
            stride,
        );
    }

    while !u.is_empty() {
        let r = active_curr.len();
        let m = u.len();
        stats.edges_scored += m;

        // 1. Build O(R + M) CSR incidence list.
        let (csr_offsets, csr_edges) = build_csr_edges(r, &u, &v);

        // 2. Score all M edges in parallel with fused kernel.
        let odds: Vec<f64> = u
            .par_iter()
            .zip(v.par_iter())
            .map(|(&a, &b)| {
                let ai = a as usize;
                let bi = b as usize;
                let n_a = counts_curr[ai];
                let n_b = counts_curr[bi];
                let sa = &stats_curr[ai * stride..(ai + 1) * stride];
                let sb = &stats_curr[bi * stride..(bi + 1) * stride];
                let join_lm = model.pair_log_marginal(n_a, sa, n_b, sb);
                let join_w = log_alpha + lgamma((n_a + n_b) as f64) + join_lm;
                join_w - (evidence_curr[ai] + evidence_curr[bi])
            })
            .collect();

        // 3. Each vertex picks its best incident edge strictly exceeding `active_cutoff`.
        let mut best_edge = select_best_edges(r, &csr_offsets, &csr_edges, &odds, active_cutoff);

        if best_edge.par_iter().all(|&e| e == u32::MAX) {
            if in_stage1 {
                // Switch to Stage 2 (unconditional t=0) and reuse the already-computed `odds`!
                in_stage1 = false;
                active_cutoff = f64::NEG_INFINITY;
                best_edge = select_best_edges(r, &csr_offsets, &csr_edges, &odds, active_cutoff);
                if best_edge.par_iter().all(|&e| e == u32::MAX) {
                    break;
                }
            } else {
                break;
            }
        }

        stats.n_rounds += 1;
        if in_stage1 {
            stats.stage1_rounds += 1;
        }

        // 4. Parallel lock-free Union-Find (root = minimum active vertex index in component).
        let uf: Vec<AtomicU32> = (0..r as u32).map(AtomicU32::new).collect();
        best_edge.par_iter().for_each(|&e| {
            if e != u32::MAX {
                let a = u[e as usize];
                let b = v[e as usize];
                uf_union(&uf, a, b);
            }
        });
        let comp_root: Vec<u32> = (0..r as u32)
            .into_par_iter()
            .map(|i| uf_find(&uf, i))
            .collect();

        // 5. Assign deterministic group IDs 0..g-1 in ascending order of `comp_root`,
        //    and build CSR child ranges for each group.
        let mut is_root = vec![0u32; r];
        for &cr in &comp_root {
            is_root[cr as usize] = 1;
        }
        let mut root_to_group = vec![0u32; r];
        let mut g = 0u32;
        for idx in 0..r {
            if is_root[idx] != 0 {
                root_to_group[idx] = g;
                g += 1;
            }
        }
        let g_usize = g as usize;

        let group_of: Vec<u32> = comp_root
            .par_iter()
            .map(|&cr| root_to_group[cr as usize])
            .collect();

        let mut group_sizes = vec![0u32; g_usize];
        for &gid in &group_of {
            group_sizes[gid as usize] += 1;
        }

        let mut group_offsets = Vec::with_capacity(g_usize + 1);
        group_offsets.push(0u32);
        let mut child_cursor = 0u32;
        for &sz in &group_sizes {
            child_cursor += sz;
            group_offsets.push(child_cursor);
        }

        // Scatter active indices into CSR child lists in deterministic ascending index order.
        let mut write_pos = group_offsets[..g_usize].to_vec();
        let mut group_children = vec![0u32; r];
        for (active_idx, &gid) in group_of.iter().enumerate() {
            let pos = write_pos[gid as usize] as usize;
            group_children[pos] = active_idx as u32;
            write_pos[gid as usize] += 1;
        }

        // Assign hierarchy node IDs for merged groups (`size >= 2`); singletons retain old node IDs.
        let first_new = used;
        let mut group_node_id = vec![0u32; g_usize];
        let mut next_new = first_new;
        for gid in 0..g_usize {
            if group_sizes[gid] >= 2 {
                group_node_id[gid] = next_new as u32;
                next_new += 1;
            } else {
                let only_child = group_children[group_offsets[gid] as usize] as usize;
                group_node_id[gid] = active_curr[only_child];
            }
        }
        let last_new = next_new;
        let new_parents_count = last_new - first_new;
        stats.parents_built += new_parents_count;

        for gid in 0..g_usize {
            if group_sizes[gid] >= 2 {
                let p_node = group_node_id[gid] as i32;
                let s = group_offsets[gid] as usize;
                let e = group_offsets[gid + 1] as usize;
                for &child_active in &group_children[s..e] {
                    parents[active_curr[child_active as usize] as usize] = p_node;
                }
            }
        }

        // 6. Parallel parent reductions into next-round frontier buffers.
        let mut stats_next = vec![0.0_f64; g_usize * stride];
        let mut counts_next = vec![0u64; g_usize];
        let mut evidence_next = vec![0.0_f64; g_usize];
        let mut group_weights = vec![0.0_f64; g_usize];

        stats_next
            .par_chunks_exact_mut(stride)
            .zip(counts_next.par_iter_mut())
            .zip(evidence_next.par_iter_mut())
            .zip(group_weights.par_iter_mut())
            .enumerate()
            .for_each(|(gid, (((out_stat, out_cnt), out_z), out_w))| {
                let s = group_offsets[gid] as usize;
                let e = group_offsets[gid + 1] as usize;
                if e - s == 1 {
                    let c_idx = group_children[s] as usize;
                    out_stat.copy_from_slice(&stats_curr[c_idx * stride..(c_idx + 1) * stride]);
                    *out_cnt = counts_curr[c_idx];
                    *out_z = evidence_curr[c_idx];
                } else {
                    let mut cnt = 0u64;
                    let mut child_z_sum = 0.0_f64;
                    for &c_idx_u32 in &group_children[s..e] {
                        let c_idx = c_idx_u32 as usize;
                        cnt += counts_curr[c_idx];
                        child_z_sum += evidence_curr[c_idx];
                        let child_stat = &stats_curr[c_idx * stride..(c_idx + 1) * stride];
                        for k in 0..stride {
                            out_stat[k] += child_stat[k];
                        }
                    }
                    model.finalize_merged(out_stat);
                    let w = log_alpha + lgamma(cnt as f64) + model.log_marginal(cnt, out_stat);
                    *out_cnt = cnt;
                    *out_w = w;
                    *out_z = log_sum_exp(w, child_z_sum);
                }
            });

        // Write new parent weights into retained hierarchy array.
        for gid in 0..g_usize {
            if group_sizes[gid] >= 2 {
                weights[group_node_id[gid] as usize] = group_weights[gid];
            }
        }

        if new_parents_count > 0 {
            levels.push((first_new, last_new));
        }
        used = last_new;

        // 7. Redirect & deduplicate edges for next round, then swap frontier buffers.
        let (next_u, next_v) = redirect_edges(&u, &v, &group_of);
        u = next_u;
        v = next_v;
        stats_curr = stats_next;
        counts_curr = counts_next;
        evidence_curr = evidence_next;
        active_curr = group_node_id;

        if !u.is_empty() {
            compact_isolated(
                &mut u,
                &mut v,
                &mut active_curr,
                &mut counts_curr,
                &mut evidence_curr,
                &mut stats_curr,
                stride,
            );
        }
    }

    parents.truncate(used);
    weights.truncate(used);

    HierarchyData {
        n_leaves: n_nodes,
        parents,
        weights,
        levels,
        alpha_build: config.alpha,
        log_leaf_const,
        stats,
    }
}

#[inline]
fn select_best_edges(
    r: usize,
    csr_offsets: &[u32],
    csr_edges: &[u32],
    odds: &[f64],
    cutoff: f64,
) -> Vec<u32> {
    (0..r)
        .into_par_iter()
        .map(|vertex| {
            let start = csr_offsets[vertex] as usize;
            let end = csr_offsets[vertex + 1] as usize;
            let mut best_score = cutoff;
            let mut best_e = u32::MAX;
            for &e in &csr_edges[start..end] {
                let score = odds[e as usize];
                if score > best_score || (score == best_score && best_e != u32::MAX && e < best_e) {
                    best_score = score;
                    best_e = e;
                }
            }
            best_e
        })
        .collect()
}

/// Drops degree-0 vertices from the active frontier and remaps `(u, v)` indices.
/// Isolated vertices retain `parents[node_id] == -1`, so they remain hierarchy roots.
fn compact_isolated(
    u: &mut [u32],
    v: &mut [u32],
    active: &mut Vec<u32>,
    counts: &mut Vec<u64>,
    evidence: &mut Vec<f64>,
    stats: &mut Vec<f64>,
    stride: usize,
) {
    let r = active.len();
    let mut live = vec![false; r];
    for (&a, &b) in u.iter().zip(v.iter()) {
        live[a as usize] = true;
        live[b as usize] = true;
    }
    if live.iter().all(|&x| x) {
        return;
    }

    let mut remap = vec![0u32; r];
    let mut kept = 0usize;
    for i in 0..r {
        if live[i] {
            remap[i] = kept as u32;
            if kept != i {
                active[kept] = active[i];
                counts[kept] = counts[i];
                evidence[kept] = evidence[i];
                stats.copy_within(i * stride..(i + 1) * stride, kept * stride);
            }
            kept += 1;
        }
    }
    active.truncate(kept);
    counts.truncate(kept);
    evidence.truncate(kept);
    stats.truncate(kept * stride);

    u.par_iter_mut().for_each(|x| *x = remap[*x as usize]);
    v.par_iter_mut().for_each(|x| *x = remap[*x as usize]);
}

#[inline]
fn uf_find(parent: &[AtomicU32], mut x: u32) -> u32 {
    loop {
        let p = parent[x as usize].load(Ordering::Acquire);
        if p == x {
            return x;
        }
        let gp = parent[p as usize].load(Ordering::Acquire);
        if gp != p {
            let _ = parent[x as usize].compare_exchange_weak(
                p,
                gp,
                Ordering::Release,
                Ordering::Relaxed,
            );
        }
        x = gp;
    }
}

#[inline]
fn uf_union(parent: &[AtomicU32], a: u32, b: u32) {
    let mut x = uf_find(parent, a);
    let mut y = uf_find(parent, b);
    while x != y {
        let (hi, lo) = if x > y { (x, y) } else { (y, x) };
        match parent[hi as usize].compare_exchange_weak(hi, lo, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => break,
            Err(_) => {
                x = uf_find(parent, x);
                y = uf_find(parent, y);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cut::{best_cut, cut_k};
    use crate::model::{BaseModel, GaussianModel};

    fn chain_edges(n: usize) -> (Vec<u32>, Vec<u32>) {
        let u: Vec<u32> = (0..(n - 1) as u32).collect();
        let v: Vec<u32> = (1..n as u32).collect();
        (u, v)
    }

    #[test]
    fn four_cell_example_rosecut_thresholds() {
        let x = [-2.0, -2.0, 2.0, 2.0];
        let (u, v) = chain_edges(4);
        let model = ModelKind::Single(BaseModel::Gaussian(
            GaussianModel::new(1, 1.0, 144.0, None).unwrap(),
        ));
        for threshold in [0.0, 0.5] {
            let cfg = FitConfig {
                alpha: 1.0,
                mode: BuildMode::RoseCut,
                threshold,
                n_threads: Some(2),
            };
            let h = fit_graph(4, &x, &u, &v, &model, &cfg).unwrap();
            let c = best_cut(&h, 1.0, true).unwrap();
            assert_eq!(
                c.labels,
                vec![0, 0, 1, 1],
                "failed for threshold={threshold}"
            );
        }
    }

    #[test]
    fn sixteen_cell_counterexample_threshold_effect() {
        let x = [
            -6.2, -5.9, -6.0, -2.2, -2.0, -1.8, -2.1, -1.9, 1.8, 2.1, 5.8, 6.0, 6.2, 5.9, 6.1, 6.0,
        ];
        let (u, v) = chain_edges(16);
        let model = ModelKind::Single(BaseModel::Gaussian(
            GaussianModel::new(1, 1.0, 144.0, None).unwrap(),
        ));

        let uncond_h = fit_graph(
            16,
            &x,
            &u,
            &v,
            &model,
            &FitConfig {
                mode: BuildMode::RoseCut,
                threshold: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(uncond_h.stats.n_rounds <= 16usize.ilog2() as usize);
        let uncond_cut = best_cut(&uncond_h, 1.0, true).unwrap();
        // t = 0 links weak outer neighbors into D-H -> 5 clusters.
        assert_eq!(uncond_cut.n_clusters, 5);

        let warm_h = fit_graph(
            16,
            &x,
            &u,
            &v,
            &model,
            &FitConfig {
                mode: BuildMode::RoseCut,
                threshold: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        let warm_cut = best_cut(&warm_h, 1.0, true).unwrap();
        // threshold = 0.5 preserves D-H -> exact 4 planted clusters!
        assert_eq!(
            warm_cut.labels,
            vec![0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3]
        );
        // And RoseCut still finishes to 1 root so coarse cuts remain available.
        assert_eq!(cut_k(&warm_h, 1, true).unwrap().n_clusters, 1);
    }

    #[test]
    fn disconnected_and_singleton_graphs_work() {
        let x = [-2.0, -2.0, 10.0];
        let u = [0u32];
        let v = [1u32];
        let model = ModelKind::Single(BaseModel::Gaussian(
            GaussianModel::new(1, 1.0, 144.0, None).unwrap(),
        ));
        let h = fit_graph(3, &x, &u, &v, &model, &FitConfig::default()).unwrap();
        assert_eq!(h.n_roots(), 2);
        let c = best_cut(&h, 1.0, true).unwrap();
        assert_eq!(c.labels, vec![0, 0, 1]);
    }
}
