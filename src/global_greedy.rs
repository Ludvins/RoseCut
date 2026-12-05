//! Serial global max-heap greedy BHC (`global_greedy`) sharing the exact model and hierarchy representation.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::engine::{BuildStats, FitConfig, HierarchyData};
use crate::math::{lgamma, log_sum_exp, logit};
use crate::model::ModelKind;

/// Fast non-cryptographic hasher for `u32` adjacency sets.
#[derive(Default)]
struct FxU32Hasher(u64);

impl Hasher for FxU32Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self
                .0
                .rotate_left(5)
                .wrapping_add(b as u64)
                .wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastSet = HashSet<u32, BuildHasherDefault<FxU32Hasher>>;

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    odds: f64,
    min_a: u32,
    min_b: u32,
    a: u32,
    b: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.odds.total_cmp(&other.odds) == Ordering::Equal
            && self.min_a == other.min_a
            && self.min_b == other.min_b
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Higher odds first; on exact ties, smaller sorted (min_a, min_b) first.
        match self.odds.total_cmp(&other.odds) {
            Ordering::Equal => (other.min_a, other.min_b).cmp(&(self.min_a, self.min_b)),
            ord => ord,
        }
    }
}

/// Runs serial global max-heap greedy BHC (`global_greedy`) on canonicalized undirected edges `(u, v)`.
pub fn fit_global_greedy(
    n_nodes: usize,
    x: &[f64],
    u: &[u32],
    v: &[u32],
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
    assert!(
        n_nodes <= (i32::MAX as usize) / 2,
        "n_nodes exceeds i32 hierarchy capacity"
    );

    let dims = model.dims();
    let stride = model.stride();
    let log_alpha = config.alpha.ln();
    let cutoff = logit(config.threshold);
    let capacity = 2 * n_nodes - 1;

    let mut parents = vec![-1i32; capacity];
    let mut weights = vec![0.0_f64; capacity];
    let mut counts = vec![0u64; capacity];
    let mut evidence = vec![0.0_f64; capacity];
    let mut minimum_cell = vec![0u32; capacity];
    let mut active = vec![false; capacity];
    let mut stat_slot = vec![0usize; capacity];
    let mut stats_buf = vec![0.0_f64; n_nodes * stride];
    let mut neighbors: Vec<FastSet> = (0..n_nodes).map(|_| FastSet::default()).collect();

    let leaf_lgamma = lgamma(1.0);
    let mut log_leaf_const = 0.0_f64;
    for i in 0..n_nodes {
        let row = &x[i * dims..(i + 1) * dims];
        let slot = &mut stats_buf[i * stride..(i + 1) * stride];
        model.init_leaf(row, slot);
        let w = log_alpha + leaf_lgamma + model.log_marginal(1, slot);
        weights[i] = w;
        evidence[i] = w;
        counts[i] = 1;
        minimum_cell[i] = i as u32;
        active[i] = true;
        stat_slot[i] = i;
        log_leaf_const += model.leaf_log_const(row);
    }

    for (&a, &b) in u.iter().zip(v.iter()) {
        neighbors[a as usize].insert(b);
        neighbors[b as usize].insert(a);
    }

    let mut heap = BinaryHeap::with_capacity(u.len());
    let mut edges_scored = 0usize;

    let score_pair = |a: usize,
                      b: usize,
                      counts: &[u64],
                      evidence: &[f64],
                      stat_slot: &[usize],
                      stats_buf: &[f64]|
     -> f64 {
        let sa = &stats_buf[stat_slot[a] * stride..(stat_slot[a] + 1) * stride];
        let sb = &stats_buf[stat_slot[b] * stride..(stat_slot[b] + 1) * stride];
        let join_lm = model.pair_log_marginal(counts[a], sa, counts[b], sb);
        let join_w = log_alpha + lgamma((counts[a] + counts[b]) as f64) + join_lm;
        join_w - (evidence[a] + evidence[b])
    };

    for (&a, &b) in u.iter().zip(v.iter()) {
        edges_scored += 1;
        let ai = a as usize;
        let bi = b as usize;
        let odds = score_pair(ai, bi, &counts, &evidence, &stat_slot, &stats_buf);
        if odds > cutoff {
            let (ma, mb) = if minimum_cell[ai] <= minimum_cell[bi] {
                (minimum_cell[ai], minimum_cell[bi])
            } else {
                (minimum_cell[bi], minimum_cell[ai])
            };
            heap.push(HeapEntry {
                odds,
                min_a: ma,
                min_b: mb,
                a,
                b,
            });
        }
    }

    let compact_limit = u.len().max(1024).saturating_mul(6);
    let mut used = n_nodes;

    while let Some(entry) = heap.pop() {
        let a = entry.a as usize;
        let b = entry.b as usize;
        if !active[a] || !active[b] {
            continue;
        }

        let node = used;
        used += 1;

        parents[a] = node as i32;
        parents[b] = node as i32;
        active[a] = false;
        active[b] = false;
        active[node] = true;

        let cnt = counts[a] + counts[b];
        counts[node] = cnt;
        minimum_cell[node] = minimum_cell[a].min(minimum_cell[b]);

        // Add sufficient statistics in-place into `slot_a` and reuse that slot for `node`.
        let slot_a = stat_slot[a];
        let slot_b = stat_slot[b];
        stat_slot[node] = slot_a;
        let (lo, hi) = if slot_a < slot_b {
            (slot_a, slot_b)
        } else {
            (slot_b, slot_a)
        };
        let (left_buf, right_buf) = stats_buf.split_at_mut(hi * stride);
        let (sa_slice, sb_slice) = if slot_a < slot_b {
            (
                &mut left_buf[lo * stride..(lo + 1) * stride],
                &right_buf[..stride],
            )
        } else {
            (
                &mut right_buf[..stride],
                &left_buf[lo * stride..(lo + 1) * stride],
            )
        };
        for k in 0..stride {
            sa_slice[k] += sb_slice[k];
        }
        model.finalize_merged(sa_slice);

        let w = log_alpha + lgamma(cnt as f64) + model.log_marginal(cnt, sa_slice);
        weights[node] = w;
        evidence[node] = log_sum_exp(w, evidence[a] + evidence[b]);

        // Steal neighbor sets so retired nodes free their hash tables immediately.
        let mut nb_a = std::mem::take(&mut neighbors[a]);
        let mut nb_b = std::mem::take(&mut neighbors[b]);
        nb_a.remove(&entry.b);
        nb_b.remove(&entry.a);
        let node_u32 = node as u32;
        for &nbr in &nb_a {
            let set = &mut neighbors[nbr as usize];
            set.remove(&entry.a);
            set.insert(node_u32);
        }
        for &nbr in &nb_b {
            let set = &mut neighbors[nbr as usize];
            set.remove(&entry.b);
            set.insert(node_u32);
        }
        if nb_a.len() < nb_b.len() {
            std::mem::swap(&mut nb_a, &mut nb_b);
        }
        nb_a.extend(nb_b);

        for &nbr in &nb_a {
            edges_scored += 1;
            let ni = nbr as usize;
            let odds = score_pair(node, ni, &counts, &evidence, &stat_slot, &stats_buf);
            if odds > cutoff {
                let (ma, mb) = if minimum_cell[node] <= minimum_cell[ni] {
                    (minimum_cell[node], minimum_cell[ni])
                } else {
                    (minimum_cell[ni], minimum_cell[node])
                };
                heap.push(HeapEntry {
                    odds,
                    min_a: ma,
                    min_b: mb,
                    a: node_u32,
                    b: nbr,
                });
            }
        }
        debug_assert_eq!(neighbors.len(), node);
        neighbors.push(nb_a);

        if heap.len() > compact_limit {
            let kept: Vec<HeapEntry> = heap
                .drain()
                .filter(|e| active[e.a as usize] && active[e.b as usize])
                .collect();
            heap = BinaryHeap::from(kept);
        }
    }

    parents.truncate(used);
    weights.truncate(used);
    let parents_built = used - n_nodes;
    let levels = if parents_built > 0 {
        vec![(n_nodes, used)]
    } else {
        Vec::new()
    };

    HierarchyData {
        n_leaves: n_nodes,
        parents,
        weights,
        levels,
        alpha_build: config.alpha,
        log_leaf_const,
        stats: BuildStats {
            n_rounds: parents_built,
            stage1_rounds: parents_built,
            edges_scored,
            parents_built,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cut::{best_cut, cut_k};
    use crate::engine::{BuildMode, fit_graph};
    use crate::model::{BaseModel, GaussianModel};

    fn chain_edges(n: usize) -> (Vec<u32>, Vec<u32>) {
        ((0..(n - 1) as u32).collect(), (1..n as u32).collect())
    }

    #[test]
    fn global_greedy_matches_three_four_and_sixteen_cell_examples() {
        let model = ModelKind::Single(BaseModel::Gaussian(
            GaussianModel::new(1, 1.0, 144.0, None).unwrap(),
        ));
        let cfg = FitConfig {
            alpha: 1.0,
            mode: BuildMode::GlobalGreedy,
            threshold: 0.5,
            n_threads: None,
        };

        // 3-cell: A+B | C
        let (u3, v3) = chain_edges(3);
        let h3 = fit_graph(3, &[-2.0, -2.0, 2.0], &u3, &v3, &model, &cfg).unwrap();
        assert_eq!(best_cut(&h3, 1.0, true).unwrap().labels, vec![0, 0, 1]);

        // 4-cell: A+B | C+D
        let (u4, v4) = chain_edges(4);
        let h4 = fit_graph(4, &[-2.0, -2.0, 2.0, 2.0], &u4, &v4, &model, &cfg).unwrap();
        assert_eq!(best_cut(&h4, 1.0, true).unwrap().labels, vec![0, 0, 1, 1]);

        // 16-cell unequal counterexample: global_greedy recovers all 4 planted groups cleanly.
        let x16 = [
            -6.2, -5.9, -6.0, -2.2, -2.0, -1.8, -2.1, -1.9, 1.8, 2.1, 5.8, 6.0, 6.2, 5.9, 6.1, 6.0,
        ];
        let (u16, v16) = chain_edges(16);
        let h16 = fit_graph(16, &x16, &u16, &v16, &model, &cfg).unwrap();
        assert_eq!(
            best_cut(&h16, 1.0, true).unwrap().labels,
            vec![0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3]
        );

        // With threshold=0.0, global_greedy builds a full binary tree to 1 root.
        let full_cfg = FitConfig {
            alpha: 1.0,
            mode: BuildMode::GlobalGreedy,
            threshold: 0.0,
            n_threads: None,
        };
        let h16_full = fit_graph(16, &x16, &u16, &v16, &model, &full_cfg).unwrap();
        assert_eq!(h16_full.n_roots(), 1);
        assert_eq!(cut_k(&h16_full, 1, true).unwrap().n_clusters, 1);
    }

    #[test]
    fn heap_entry_eq_matches_ord_for_signed_zero() {
        let pos_zero = HeapEntry {
            odds: 0.0_f64,
            min_a: 1,
            min_b: 2,
            a: 1,
            b: 2,
        };
        let neg_zero = HeapEntry {
            odds: -0.0_f64,
            min_a: 1,
            min_b: 2,
            a: 1,
            b: 2,
        };
        assert_eq!(
            pos_zero == neg_zero,
            pos_zero.cmp(&neg_zero) == Ordering::Equal
        );
    }
}
