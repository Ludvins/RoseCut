// Exact O(N) dynamic-programming RoseCut tree cuts, concentration search, and metrics.

import { lgamma } from "./rosecut-engine.js?v=14";

export function logCrpNorm(n, logAlpha) {
  if (n <= 0) return 0.0;
  if (n === 1) return logAlpha;
  if (logAlpha <= -40.0) return logAlpha + lgamma(n);
  if (logAlpha >= 700.0) return n * logAlpha;
  const alpha = Math.exp(logAlpha);
  if (alpha >= 1e4 * n) {
    const s1 = 0.5 * n * (n - 1);
    const s2 = (n * (n - 1) * (2 * n - 1)) / 6.0;
    const s3 = s1 * s1;
    const inv = 1.0 / alpha;
    return n * logAlpha + s1 * inv - 0.5 * s2 * inv * inv + (s3 / 3.0) * inv * inv * inv;
  }
  return logAlpha + lgamma(alpha + n) - lgamma(alpha + 1.0);
}

export function decodeUint8Base64(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

export function decodeUint16Base64(b64) {
  const bytes = decodeUint8Base64(b64);
  return new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 1);
}

export function decodeInt32Base64(b64) {
  const bytes = decodeUint8Base64(b64);
  return new Int32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 2);
}

export function decodeFloat64Base64(b64) {
  const bytes = decodeUint8Base64(b64);
  return new Float64Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 3);
}

export function hydrateHierarchy(raw) {
  const parents = raw.parents_b64
    ? decodeInt32Base64(raw.parents_b64)
    : Int32Array.from(raw.parents);
  const weights = raw.weights_b64
    ? decodeFloat64Base64(raw.weights_b64)
    : Float64Array.from(raw.weights);
  return {
    nLeaves: raw.n_leaves,
    nNodes: parents.length,
    nRoots: raw.n_roots,
    alphaBuild: raw.alpha_build,
    logLeafConst: raw.log_leaf_const ?? 0.0,
    nRounds: raw.n_rounds,
    stage1Rounds: raw.stage1_rounds ?? raw.n_rounds,
    edgesScored: raw.edges_scored,
    parentsBuilt: raw.parents_built,
    levels: raw.levels,
    parents,
    weights,
  };
}

export function bestCutLogAlpha(hierarchy, logAlpha, relabel = true) {
  const { nLeaves, nNodes, parents, weights, levels, alphaBuild } = hierarchy;
  const delta = logAlpha - Math.log(alphaBuild);

  const keep = new Uint8Array(nNodes);
  const nodeWeight = new Float64Array(nNodes);
  const bestScore = new Float64Array(nNodes);
  const childSum = new Float64Array(nNodes);

  for (let i = 0; i < nLeaves; i += 1) {
    const u = weights[i] + delta;
    nodeWeight[i] = u;
    keep[i] = 1;
    bestScore[i] = u;
    const p = parents[i];
    if (p >= 0) {
      childSum[p] += u;
    }
  }

  for (let lv = 0; lv < levels.length; lv += 1) {
    const [start, end] = levels[lv];
    for (let id = start; id < end; id += 1) {
      const u = weights[id] + delta;
      const v = childSum[id];
      nodeWeight[id] = u;
      const takeParent = u >= v;
      keep[id] = takeParent ? 1 : 0;
      const val = takeParent ? u : v;
      bestScore[id] = val;
      const p = parents[id];
      if (p >= 0) {
        childSum[p] += val;
      }
    }
  }

  let logScore = 0;
  const owner = new Int32Array(nNodes);
  owner.fill(-1);

  for (let id = nNodes - 1; id >= 0; id -= 1) {
    const p = parents[id];
    if (p < 0) {
      logScore += bestScore[id];
    }
    const inherited = p >= 0 ? owner[p] : -1;
    if (inherited >= 0) {
      owner[id] = inherited;
    } else if (keep[id]) {
      owner[id] = id;
    }
  }

  const labels = new Int32Array(nLeaves);
  for (let i = 0; i < nLeaves; i += 1) {
    labels[i] = owner[i];
  }

  let nClusters = 0;
  if (relabel) {
    const remap = new Int32Array(nNodes);
    remap.fill(-1);
    for (let i = 0; i < nLeaves; i += 1) {
      const old = labels[i];
      let mapped = remap[old];
      if (mapped < 0) {
        mapped = nClusters;
        remap[old] = mapped;
        nClusters += 1;
      }
      labels[i] = mapped;
    }
  } else {
    const seen = new Uint8Array(nNodes);
    for (let i = 0; i < nLeaves; i += 1) {
      const idx = labels[i];
      if (!seen[idx]) {
        seen[idx] = 1;
        nClusters += 1;
      }
    }
  }

  const exactLogScore = logScore + (hierarchy.logLeafConst ?? 0.0) - logCrpNorm(nLeaves, logAlpha);

  return {
    labels,
    nClusters,
    logScore: exactLogScore,
    alpha: Math.exp(logAlpha),
    logAlpha,
    keep,
    owner,
    nodeWeight,
    childSum,
  };
}

export function countClustersAt(hierarchy, logAlpha) {
  const { nLeaves, nNodes, parents, weights, levels, alphaBuild } = hierarchy;
  const delta = logAlpha - Math.log(alphaBuild);
  const childSum = new Float64Array(nNodes);
  const units = new Int32Array(nNodes);

  for (let i = 0; i < nLeaves; i += 1) {
    const u = weights[i] + delta;
    units[i] = 1;
    const p = parents[i];
    if (p >= 0) {
      childSum[p] += u;
      units[p] += 1;
    }
  }

  for (let lv = 0; lv < levels.length; lv += 1) {
    const [start, end] = levels[lv];
    for (let id = start; id < end; id += 1) {
      const u = weights[id] + delta;
      const v = childSum[id];
      const takeParent = u >= v;
      const val = takeParent ? u : v;
      const cnt = takeParent ? 1 : units[id];
      units[id] = cnt;
      const p = parents[id];
      if (p >= 0) {
        childSum[p] += val;
        units[p] += cnt;
      }
    }
  }

  let total = 0;
  for (let id = 0; id < nNodes; id += 1) {
    if (parents[id] < 0) {
      total += units[id];
    }
  }
  return total;
}

export function cutK(hierarchy, targetK, relabel = true) {
  if (hierarchy.nLeaves === 0) {
    return bestCutLogAlpha(hierarchy, Math.log(hierarchy.alphaBuild), relabel);
  }
  const target = Math.max(hierarchy.nRoots, Math.min(hierarchy.nLeaves, targetK));
  const baseLa = Math.log(hierarchy.alphaBuild);
  const baseCut = bestCutLogAlpha(hierarchy, baseLa, relabel);
  if (baseCut.nClusters === target) {
    return baseCut;
  }

  let bestLa = baseLa;
  let bestDiff = Math.abs(baseCut.nClusters - target);
  let lowLa = baseLa;
  let highLa = baseLa;

  if (baseCut.nClusters > target) {
    let step = 1.0;
    let lo = baseLa - step;
    for (let iter = 0; iter < 60; iter += 1) {
      const k = countClustersAt(hierarchy, lo);
      const diff = Math.abs(k - target);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestLa = lo;
      }
      if (k <= target || lo < -1e12) {
        break;
      }
      step *= 2.0;
      lo = baseLa - step;
    }
    lowLa = lo;
  } else {
    let step = 1.0;
    let hi = baseLa + step;
    for (let iter = 0; iter < 60; iter += 1) {
      const k = countClustersAt(hierarchy, hi);
      const diff = Math.abs(k - target);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestLa = hi;
      }
      if (k >= target || hi > 1e12) {
        break;
      }
      step *= 2.0;
      hi = baseLa + step;
    }
    highLa = hi;
  }

  if (bestDiff > 0) {
    for (let iter = 0; iter < 55; iter += 1) {
      const mid = 0.5 * (lowLa + highLa);
      const k = countClustersAt(hierarchy, mid);
      const diff = Math.abs(k - target);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestLa = mid;
      }
      if (k === target) {
        bestLa = mid;
        break;
      } else if (k < target) {
        lowLa = mid;
      } else {
        highLa = mid;
      }
    }
  }

  return bestCutLogAlpha(hierarchy, bestLa, relabel);
}

export function cutPath(hierarchy, nSteps = 64, padFrac = 0.25) {
  const minK = hierarchy.nRoots;
  const maxK = hierarchy.nLeaves;
  const baseLa = Math.log(hierarchy.alphaBuild);

  let lo = baseLa;
  let step = 1.0;
  for (let i = 0; i < 60; i += 1) {
    if (countClustersAt(hierarchy, lo) <= minK) {
      break;
    }
    lo = baseLa - step;
    step *= 2.0;
  }

  let hi = baseLa;
  step = 1.0;
  for (let i = 0; i < 60; i += 1) {
    if (countClustersAt(hierarchy, hi) >= maxK) {
      break;
    }
    hi = baseLa + step;
    step *= 2.0;
  }

  let a = lo;
  let b = hi;
  for (let i = 0; i < 30; i += 1) {
    const mid = 0.5 * (a + b);
    if (countClustersAt(hierarchy, mid) <= minK) {
      a = mid;
    } else {
      b = mid;
    }
  }
  const tightLo = a;

  let hiA = tightLo;
  let hiB = hi;
  for (let i = 0; i < 30; i += 1) {
    const mid = 0.5 * (hiA + hiB);
    if (countClustersAt(hierarchy, mid) >= maxK) {
      hiB = mid;
    } else {
      hiA = mid;
    }
  }
  const tightHi = hiB;

  const coreSpan = Math.max(8, tightHi - tightLo);
  const pad = Math.max(15, coreSpan * padFrac);
  const plotLo = Math.floor(tightLo - pad);
  const plotHi = Math.ceil(tightHi + pad);

  const interiorSteps = Math.max(2, nSteps - 2);
  const samplePoints = [plotLo, tightLo];
  for (let i = 1; i < interiorSteps - 1; i += 1) {
    const t = i / (interiorSteps - 1);
    samplePoints.push(tightLo + t * (tightHi - tightLo));
  }
  samplePoints.push(tightHi, plotHi);

  const out = [];
  for (let i = 0; i < samplePoints.length; i += 1) {
    const la = samplePoints[i];
    const c = bestCutLogAlpha(hierarchy, la, false);
    out.push({
      logAlpha: la,
      alpha: c.alpha,
      nClusters: c.nClusters,
      logScore: c.logScore,
    });
  }
  out.tightLo = tightLo;
  out.tightHi = tightHi;
  return out;
}

export function adjustedRandIndex(truth, pred) {
  const n = truth.length;
  if (n <= 1) {
    return 1.0;
  }
  const rowCounts = new Map();
  const colCounts = new Map();
  const pairCounts = new Map();

  for (let i = 0; i < n; i += 1) {
    const r = truth[i];
    const c = pred[i];
    rowCounts.set(r, (rowCounts.get(r) ?? 0) + 1);
    colCounts.set(c, (colCounts.get(c) ?? 0) + 1);
    const key = `${r}:${c}`;
    pairCounts.set(key, (pairCounts.get(key) ?? 0) + 1);
  }

  const comb2 = (v) => (v * (v - 1)) / 2;
  let sumPairs = 0;
  for (const cnt of pairCounts.values()) {
    sumPairs += comb2(cnt);
  }
  let sumRows = 0;
  for (const cnt of rowCounts.values()) {
    sumRows += comb2(cnt);
  }
  let sumCols = 0;
  for (const cnt of colCounts.values()) {
    sumCols += comb2(cnt);
  }

  const total = comb2(n);
  const expected = (sumRows * sumCols) / total;
  const maxIdx = 0.5 * (sumRows + sumCols);
  if (maxIdx === expected) {
    return 1.0;
  }
  return (sumPairs - expected) / (maxIdx - expected);
}

export function majorityPurity(labels, fieldIds) {
  let validCount = 0;
  let maxCluster = -1;
  let maxField = -1;
  for (let i = 0; i < labels.length; i += 1) {
    const fid = fieldIds[i];
    const cid = labels[i];
    if (cid >= 0 && fid !== 65535) {
      validCount += 1;
      if (cid > maxCluster) maxCluster = cid;
      if (fid > maxField) maxField = fid;
    }
  }
  if (validCount === 0 || maxCluster < 0 || maxField < 0) {
    return 0.0;
  }
  const stride = maxField + 1;
  const pairCounts = new Map();
  const bestPerCluster = new Int32Array(maxCluster + 1);

  for (let i = 0; i < labels.length; i += 1) {
    const fid = fieldIds[i];
    const cid = labels[i];
    if (cid >= 0 && fid !== 65535) {
      const key = cid * stride + fid;
      const next = (pairCounts.get(key) ?? 0) + 1;
      pairCounts.set(key, next);
      if (next > bestPerCluster[cid]) {
        bestPerCluster[cid] = next;
      }
    }
  }

  let correct = 0;
  for (let c = 0; c <= maxCluster; c += 1) {
    correct += bestPerCluster[c];
  }
  return (100.0 * correct) / validCount;
}
