//! Sparse graph canonicalization, parallel CSR construction, edge redirection, and grid builders.

use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};

/// Return type for grid graph builders: `(n_valid, u, v, index_map)`.
pub type GridEdges = (usize, Vec<u32>, Vec<u32>, Vec<i32>);

/// Validates, canonicalizes (`min < max`), and deduplicates an undirected edge list.
///
/// Self-loops (`u[e] == v[e]`) are dropped. Returns `Err` if `u.len() != v.len()`
/// or any vertex index is `>= n_nodes`.
pub fn canonicalize_edges(
    n_nodes: usize,
    u: &[u32],
    v: &[u32],
) -> Result<(Vec<u32>, Vec<u32>), String> {
    if u.len() != v.len() {
        return Err(format!(
            "edge endpoint arrays must have equal length (got {} and {})",
            u.len(),
            v.len()
        ));
    }
    let invalid = u
        .par_iter()
        .zip(v.par_iter())
        .find_any(|&(&a, &b)| (a as usize) >= n_nodes || (b as usize) >= n_nodes);
    if let Some((&a, &b)) = invalid {
        return Err(format!(
            "edge endpoint ({a}, {b}) out of bounds for {n_nodes} nodes"
        ));
    }

    let mut keys: Vec<u64> = u
        .par_iter()
        .zip(v.par_iter())
        .filter_map(|(&a, &b)| {
            if a == b {
                None
            } else if a < b {
                Some(((a as u64) << 32) | (b as u64))
            } else {
                Some(((b as u64) << 32) | (a as u64))
            }
        })
        .collect();

    keys.par_sort_unstable();
    keys.dedup();

    Ok(unpack_edge_keys(&keys))
}

/// Redirects edges through `group_of`, removing self-loops and deduplicating parallel edges.
///
/// Returns canonical sorted `(u, v)` with `u[e] < v[e]`.
pub fn redirect_edges(u: &[u32], v: &[u32], group_of: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut keys: Vec<u64> = u
        .par_iter()
        .zip(v.par_iter())
        .filter_map(|(&a, &b)| {
            let ga = group_of[a as usize];
            let gb = group_of[b as usize];
            if ga == gb {
                None
            } else if ga < gb {
                Some(((ga as u64) << 32) | (gb as u64))
            } else {
                Some(((gb as u64) << 32) | (ga as u64))
            }
        })
        .collect();

    keys.par_sort_unstable();
    keys.dedup();

    unpack_edge_keys(&keys)
}

#[inline]
fn unpack_edge_keys(keys: &[u64]) -> (Vec<u32>, Vec<u32>) {
    let mut out_u = Vec::with_capacity(keys.len());
    let mut out_v = Vec::with_capacity(keys.len());
    for &key in keys {
        out_u.push((key >> 32) as u32);
        out_v.push(key as u32);
    }
    (out_u, out_v)
}

/// Builds a symmetric CSR incidence index `(offsets, incident_edge_ids)` in O(R + M) work.
///
/// For each vertex `x in 0..n_vertices`, `incident_edge_ids[offsets[x]..offsets[x+1]]`
/// contains all edge indices `e` incident to `x`.
pub fn build_csr_edges(n_vertices: usize, u: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let degrees: Vec<AtomicU32> = (0..n_vertices).map(|_| AtomicU32::new(0)).collect();
    u.par_iter().zip(v.par_iter()).for_each(|(&a, &b)| {
        degrees[a as usize].fetch_add(1, Ordering::Relaxed);
        degrees[b as usize].fetch_add(1, Ordering::Relaxed);
    });

    let mut offsets = Vec::with_capacity(n_vertices + 1);
    offsets.push(0u32);
    let mut total = 0u32;
    for d in &degrees {
        total += d.load(Ordering::Relaxed);
        offsets.push(total);
    }

    let cursors: Vec<AtomicU32> = offsets[..n_vertices]
        .iter()
        .map(|&off| AtomicU32::new(off))
        .collect();
    let incident: Vec<AtomicU32> = (0..total as usize).map(|_| AtomicU32::new(0)).collect();

    u.par_iter()
        .zip(v.par_iter())
        .enumerate()
        .for_each(|(e, (&a, &b))| {
            let e_u32 = e as u32;
            let pos_a = cursors[a as usize].fetch_add(1, Ordering::Relaxed) as usize;
            let pos_b = cursors[b as usize].fetch_add(1, Ordering::Relaxed) as usize;
            incident[pos_a].store(e_u32, Ordering::Relaxed);
            incident[pos_b].store(e_u32, Ordering::Relaxed);
        });

    let incident_u32: Vec<u32> = incident.into_iter().map(AtomicU32::into_inner).collect();
    (offsets, incident_u32)
}

/// Builds a 2D pixel grid graph with 4- or 8-connectivity and an optional validity mask.
///
/// Returns `(n_valid, u, v, pixel_to_node)` where masked-out pixels receive `-1` in `pixel_to_node`.
pub fn grid_2d_edges(
    height: usize,
    width: usize,
    connectivity: u8,
    mask: Option<&[bool]>,
) -> Result<GridEdges, String> {
    if connectivity != 4 && connectivity != 8 {
        return Err(format!(
            "2D grid connectivity must be 4 or 8 (got {connectivity})"
        ));
    }
    let total = height
        .checked_mul(width)
        .ok_or_else(|| "grid dimensions overflow usize".to_string())?;
    if let Some(m) = mask
        && m.len() != total
    {
        return Err(format!(
            "mask length ({}) does not match grid size ({height} x {width} = {total})",
            m.len()
        ));
    }

    let mut pixel_to_node = vec![-1i32; total];
    let mut n_valid = 0usize;
    for idx in 0..total {
        if mask.is_none_or(|m| m[idx]) {
            pixel_to_node[idx] = n_valid as i32;
            n_valid += 1;
        }
    }

    let approx_edges = n_valid.saturating_mul(if connectivity == 4 { 2 } else { 4 });
    let mut u = Vec::with_capacity(approx_edges);
    let mut v = Vec::with_capacity(approx_edges);

    for r in 0..height {
        for c in 0..width {
            let a = pixel_to_node[r * width + c];
            if a < 0 {
                continue;
            }
            let a_u32 = a as u32;
            if c + 1 < width {
                let b = pixel_to_node[r * width + (c + 1)];
                if b >= 0 {
                    u.push(a_u32);
                    v.push(b as u32);
                }
            }
            if r + 1 < height {
                let b = pixel_to_node[(r + 1) * width + c];
                if b >= 0 {
                    u.push(a_u32);
                    v.push(b as u32);
                }
            }
            if connectivity == 8 && r + 1 < height {
                if c + 1 < width {
                    let b = pixel_to_node[(r + 1) * width + (c + 1)];
                    if b >= 0 {
                        u.push(a_u32);
                        v.push(b as u32);
                    }
                }
                if c > 0 {
                    let b = pixel_to_node[(r + 1) * width + (c - 1)];
                    if b >= 0 {
                        u.push(a_u32);
                        v.push(b as u32);
                    }
                }
            }
        }
    }

    Ok((n_valid, u, v, pixel_to_node))
}

/// Builds a 3D voxel grid graph with 6- or 26-connectivity and an optional validity mask.
///
/// Returns `(n_valid, u, v, voxel_to_node)` where masked-out voxels receive `-1` in `voxel_to_node`.
pub fn grid_3d_edges(
    depth: usize,
    height: usize,
    width: usize,
    connectivity: u8,
    mask: Option<&[bool]>,
) -> Result<GridEdges, String> {
    if connectivity != 6 && connectivity != 26 {
        return Err(format!(
            "3D grid connectivity must be 6 or 26 (got {connectivity})"
        ));
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| "grid dimensions overflow usize".to_string())?;
    let total = depth
        .checked_mul(hw)
        .ok_or_else(|| "grid dimensions overflow usize".to_string())?;
    if let Some(m) = mask
        && m.len() != total
    {
        return Err(format!(
            "mask length ({}) does not match grid size ({depth} x {height} x {width} = {total})",
            m.len()
        ));
    }

    let mut voxel_to_node = vec![-1i32; total];
    let mut n_valid = 0usize;
    for idx in 0..total {
        if mask.is_none_or(|m| m[idx]) {
            voxel_to_node[idx] = n_valid as i32;
            n_valid += 1;
        }
    }

    let mut offsets: Vec<(isize, isize, isize)> = Vec::new();
    if connectivity == 6 {
        offsets.extend([(0, 0, 1), (0, 1, 0), (1, 0, 0)]);
    } else {
        for dz in -1isize..=1 {
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let linear = dz * (hw as isize) + dy * (width as isize) + dx;
                    if linear > 0 {
                        offsets.push((dz, dy, dx));
                    }
                }
            }
        }
    }

    let mut u = Vec::with_capacity(n_valid.saturating_mul(offsets.len()));
    let mut v = Vec::with_capacity(n_valid.saturating_mul(offsets.len()));

    for z in 0..depth {
        for y in 0..height {
            for x in 0..width {
                let a = voxel_to_node[z * hw + y * width + x];
                if a < 0 {
                    continue;
                }
                let a_u32 = a as u32;
                for &(dz, dy, dx) in &offsets {
                    let nz = z as isize + dz;
                    let ny = y as isize + dy;
                    let nx = x as isize + dx;
                    if nz >= 0
                        && nz < depth as isize
                        && ny >= 0
                        && ny < height as isize
                        && nx >= 0
                        && nx < width as isize
                    {
                        let b = voxel_to_node
                            [(nz as usize) * hw + (ny as usize) * width + (nx as usize)];
                        if b >= 0 {
                            u.push(a_u32);
                            v.push(b as u32);
                        }
                    }
                }
            }
        }
    }

    Ok((n_valid, u, v, voxel_to_node))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalize_dedups_and_drops_self_loops() {
        let (u, v) = canonicalize_edges(4, &[2, 0, 1, 3], &[0, 2, 1, 1]).unwrap();
        assert_eq!(u, vec![0, 1]);
        assert_eq!(v, vec![2, 3]);
    }

    #[test]
    fn canonicalize_rejects_out_of_bounds() {
        assert!(canonicalize_edges(3, &[0], &[3]).is_err());
        assert!(canonicalize_edges(3, &[0, 1], &[1]).is_err());
    }

    #[test]
    fn grid_2d_with_mask_builds_expected_edges() {
        // 2x2 grid with bottom-left masked out:
        // [0, 1]
        // [X, 2]
        let mask = [true, true, false, true];
        let (n, u, v, map) = grid_2d_edges(2, 2, 4, Some(&mask)).unwrap();
        assert_eq!(n, 3);
        assert_eq!(map, vec![0, 1, -1, 2]);
        assert_eq!(u, vec![0, 1]);
        assert_eq!(v, vec![1, 2]);
    }

    #[test]
    fn grid_3d_26_connectivity_on_2x2x2_is_complete() {
        let (n, u, v, _) = grid_3d_edges(2, 2, 2, 26, None).unwrap();
        assert_eq!(n, 8);
        assert_eq!(u.len(), 28); // C(8, 2) = 28
        assert_eq!(v.len(), 28);
    }

    #[test]
    fn csr_edges_matches_incidences() {
        let u = [0, 0, 1];
        let v = [1, 2, 2];
        let (offsets, inc) = build_csr_edges(4, &u, &v);
        assert_eq!(offsets, vec![0, 2, 4, 6, 6]);
        for node in 0..3 {
            let mut slice = inc[offsets[node] as usize..offsets[node + 1] as usize].to_vec();
            slice.sort_unstable();
            match node {
                0 => assert_eq!(slice, vec![0, 1]),
                1 => assert_eq!(slice, vec![0, 2]),
                2 => assert_eq!(slice, vec![1, 2]),
                _ => unreachable!(),
            }
        }
    }
}
