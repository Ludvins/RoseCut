// Pure-JS exact port of RoseCut's mathematical kernels and graph contraction engine.

const LANCZOS_G = 7.0;
const LANCZOS_P = [
  0.9999999999998099,
  676.5203681218851,
  -1259.1392167224028,
  771.3234287776531,
  -176.6150291621406,
  12.507343278686905,
  -0.13857109526572012,
  9.984369578019572e-6,
  1.5056327351493116e-7,
];

export function lgamma(x) {
  if (x === 1.0 || x === 2.0) return 0.0;
  if (x < 0.5) {
    return Math.log(Math.PI) - Math.log(Math.abs(Math.sin(Math.PI * x))) - lgamma(1.0 - x);
  }
  const z = x - 1.0;
  let sum = LANCZOS_P[0];
  for (let i = 1; i < LANCZOS_P.length; i += 1) {
    sum += LANCZOS_P[i] / (z + i);
  }
  const t = z + LANCZOS_G + 0.5;
  return 0.5 * Math.log(2.0 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(sum);
}

export function logSumExp(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const hi = a >= b ? a : b;
  const lo = a >= b ? b : a;
  return hi + Math.log1p(Math.exp(lo - hi));
}

export function logit(p) {
  if (p <= 0.0) return -Infinity;
  if (p === 0.5) return 0.0;
  if (p >= 1.0) return Infinity;
  return Math.log(p / (1.0 - p));
}

export function safeStandardize(points) {
  const n = points.length;
  if (n === 0) return { data: new Float64Array(0), dims: 0 };
  const dims = points[0].length;
  const mean = new Float64Array(dims);
  for (let i = 0; i < n; i += 1) {
    const row = points[i];
    for (let j = 0; j < dims; j += 1) {
      mean[j] += row[j];
    }
  }
  for (let j = 0; j < dims; j += 1) {
    mean[j] /= n;
  }

  const variance = new Float64Array(dims);
  for (let i = 0; i < n; i += 1) {
    const row = points[i];
    for (let j = 0; j < dims; j += 1) {
      const diff = row[j] - mean[j];
      variance[j] += diff * diff;
    }
  }
  const invStd = new Float64Array(dims);
  for (let j = 0; j < dims; j += 1) {
    const s = Math.sqrt(variance[j] / n);
    invStd[j] = !Number.isFinite(s) || s <= 1e-12 ? 1.0 : 1.0 / s;
  }

  const data = new Float64Array(n * dims);
  for (let i = 0; i < n; i += 1) {
    const row = points[i];
    const base = i * dims;
    for (let j = 0; j < dims; j += 1) {
      data[base + j] = (row[j] - mean[j]) * invStd[j];
    }
  }
  return { data, dims };
}

export function flattenPoints(points) {
  const n = points.length;
  if (n === 0) return { data: new Float64Array(0), dims: 0 };
  const dims = points[0].length;
  const data = new Float64Array(n * dims);
  for (let i = 0; i < n; i += 1) {
    const row = points[i];
    const base = i * dims;
    for (let j = 0; j < dims; j += 1) {
      data[base + j] = row[j];
    }
  }
  return { data, dims };
}

function normalizePriorMean(priorMean, dims) {
  if (priorMean === null || priorMean === undefined) {
    return new Float64Array(dims);
  }
  if (typeof priorMean === "number") {
    return new Float64Array(dims).fill(priorMean);
  }
  return Float64Array.from(priorMean);
}

export function makeGaussianModel(dims, variance = 1.0, priorVariance = 1.0, priorMean = null) {
  const kappa = variance / priorVariance;
  const mu0 = normalizePriorMean(priorMean, dims);
  const stride = dims + 1;
  return {
    dims,
    stride,
    initLeaf(x, xOffset, out, outOffset) {
      let normSq = 0.0;
      for (let j = 0; j < dims; j += 1) {
        const v = x[xOffset + j] - mu0[j];
        out[outOffset + j] = v;
        normSq += v * v;
      }
      out[outOffset + dims] = normSq;
    },
    finalizeMerged(out, offset) {
      let normSq = 0.0;
      for (let j = 0; j < dims; j += 1) {
        const v = out[offset + j];
        normSq += v * v;
      }
      out[offset + dims] = normSq;
    },
    logMarginal(n, stats, offset) {
      const nf = n;
      return (
        -0.5 * dims * Math.log1p(nf / kappa) +
        stats[offset + dims] / (2.0 * variance * (nf + kappa))
      );
    },
    pairLogMarginal(nA, a, offA, nB, b, offB) {
      let dot = 0.0;
      for (let j = 0; j < dims; j += 1) {
        dot += a[offA + j] * b[offB + j];
      }
      const normSq = Math.max(0.0, a[offA + dims] + b[offB + dims] + 2.0 * dot);
      const nf = nA + nB;
      return -0.5 * dims * Math.log1p(nf / kappa) + normSq / (2.0 * variance * (nf + kappa));
    },
    leafLogConst(x, xOffset) {
      let normSq = 0.0;
      for (let j = 0; j < dims; j += 1) {
        const v = x[xOffset + j] - mu0[j];
        normSq += v * v;
      }
      return -0.5 * dims * Math.log(2.0 * Math.PI * variance) - normSq / (2.0 * variance);
    },
  };
}

export function makeNigModel(
  dims,
  xFlat,
  nNodes,
  kappa0 = 0.01,
  a0 = 1.0,
  b0 = null,
  priorMean = null,
) {
  const mu0 = normalizePriorMean(priorMean, dims);
  let b0Vec;
  if (b0 !== null) {
    b0Vec = Array.isArray(b0) ? Float64Array.from(b0) : new Float64Array(dims).fill(b0);
  } else {
    b0Vec = new Float64Array(dims);
    if (nNodes > 0) {
      const mean = new Float64Array(dims);
      for (let i = 0; i < nNodes; i += 1) {
        const base = i * dims;
        for (let j = 0; j < dims; j += 1) mean[j] += xFlat[base + j];
      }
      for (let j = 0; j < dims; j += 1) mean[j] /= nNodes;

      const colVar = new Float64Array(dims);
      for (let i = 0; i < nNodes; i += 1) {
        const base = i * dims;
        for (let j = 0; j < dims; j += 1) {
          const d = xFlat[base + j] - mean[j];
          colVar[j] += d * d;
        }
      }
      for (let j = 0; j < dims; j += 1) {
        b0Vec[j] = 0.25 * a0 * Math.max(colVar[j] / nNodes, 1e-6);
      }
    } else {
      b0Vec.fill(0.25 * a0);
    }
  }

  let constTerm = -dims * lgamma(a0);
  for (let j = 0; j < dims; j += 1) {
    constTerm += a0 * Math.log(b0Vec[j]);
  }
  const stride = 2 * dims;

  return {
    dims,
    stride,
    initLeaf(x, xOffset, out, outOffset) {
      for (let j = 0; j < dims; j += 1) {
        const v = x[xOffset + j] - mu0[j];
        out[outOffset + j] = v;
        out[outOffset + dims + j] = v * v;
      }
    },
    finalizeMerged() {},
    logMarginal(n, stats, offset) {
      const an = a0 + 0.5 * n;
      const kappaN = kappa0 + n;
      const common = dims * (lgamma(an) + 0.5 * Math.log(kappa0 / kappaN)) + constTerm;
      let sumLogBn = 0.0;
      for (let j = 0; j < dims; j += 1) {
        const s = stats[offset + j];
        const q = stats[offset + dims + j];
        const ss = Math.max(0.0, q - (s * s) / kappaN);
        sumLogBn += Math.log(b0Vec[j] + 0.5 * ss);
      }
      return common - an * sumLogBn;
    },
    pairLogMarginal(nA, a, offA, nB, b, offB) {
      const nf = nA + nB;
      const an = a0 + 0.5 * nf;
      const kappaN = kappa0 + nf;
      const common = dims * (lgamma(an) + 0.5 * Math.log(kappa0 / kappaN)) + constTerm;
      let sumLogBn = 0.0;
      for (let j = 0; j < dims; j += 1) {
        const s = a[offA + j] + b[offB + j];
        const q = a[offA + dims + j] + b[offB + dims + j];
        const ss = Math.max(0.0, q - (s * s) / kappaN);
        sumLogBn += Math.log(b0Vec[j] + 0.5 * ss);
      }
      return common - an * sumLogBn;
    },
    leafLogConst() {
      return -0.5 * dims * Math.log(2.0 * Math.PI);
    },
  };
}

export function buildKnnGraphJs(points, k) {
  const n = points.length;
  if (n <= 1) {
    return { u: new Uint32Array(0), v: new Uint32Array(0) };
  }
  const kk = Math.max(1, Math.min(n - 1, k));
  const dims = points[0].length;
  const rawU = [];
  const rawV = [];

  for (let i = 0; i < n; i += 1) {
    const dists = [];
    const pi = points[i];
    for (let j = 0; j < n; j += 1) {
      if (i === j) continue;
      const pj = points[j];
      let d2 = 0.0;
      for (let d = 0; d < dims; d += 1) {
        const diff = pi[d] - pj[d];
        d2 += diff * diff;
      }
      dists.push({ j, d2 });
    }
    dists.sort((a, b) => a.d2 - b.d2);
    for (let t = 0; t < kk; t += 1) {
      rawU.push(i);
      rawV.push(dists[t].j);
    }
  }

  // Union-Find to bridge any disconnected components along shortest cross-component edges
  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (x) => {
    let cur = x;
    while (parent[cur] !== cur) {
      parent[cur] = parent[parent[cur]];
      cur = parent[cur];
    }
    return cur;
  };
  const unite = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra === rb) return false;
    parent[rb] = ra;
    return true;
  };
  for (let e = 0; e < rawU.length; e += 1) {
    unite(rawU[e], rawV[e]);
  }

  while (true) {
    const roots = new Set();
    for (let i = 0; i < n; i += 1) roots.add(find(i));
    if (roots.size <= 1) break;

    let bestA = -1;
    let bestB = -1;
    let bestD2 = Infinity;
    for (let i = 0; i < n; i += 1) {
      const ri = find(i);
      const pi = points[i];
      for (let j = i + 1; j < n; j += 1) {
        if (find(j) === ri) continue;
        const pj = points[j];
        let d2 = 0.0;
        for (let d = 0; d < dims; d += 1) {
          const diff = pi[d] - pj[d];
          d2 += diff * diff;
        }
        if (d2 < bestD2) {
          bestD2 = d2;
          bestA = i;
          bestB = j;
        }
      }
    }
    if (bestA < 0) break;
    rawU.push(bestA);
    rawV.push(bestB);
    unite(bestA, bestB);
  }

  return canonicalizeEdges(Uint32Array.from(rawU), Uint32Array.from(rawV));
}

export function canonicalizeEdges(uRaw, vRaw) {
  const keys = [];
  for (let i = 0; i < uRaw.length; i += 1) {
    const a = uRaw[i];
    const b = vRaw[i];
    if (a === b) continue;
    keys.push(a < b ? a * 4294967296 + b : b * 4294967296 + a);
  }
  keys.sort((a, b) => a - b);
  const outU = [];
  const outV = [];
  let prev = -1;
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i];
    if (k === prev) continue;
    prev = k;
    outU.push(Math.floor(k / 4294967296));
    outV.push(k % 4294967296);
  }
  return { u: Uint32Array.from(outU), v: Uint32Array.from(outV) };
}

function redirectEdges(u, v, groupOf) {
  const keys = [];
  for (let i = 0; i < u.length; i += 1) {
    const ga = groupOf[u[i]];
    const gb = groupOf[v[i]];
    if (ga === gb) continue;
    keys.push(ga < gb ? ga * 4294967296 + gb : gb * 4294967296 + ga);
  }
  keys.sort((a, b) => a - b);
  const outU = [];
  const outV = [];
  let prev = -1;
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i];
    if (k === prev) continue;
    prev = k;
    outU.push(Math.floor(k / 4294967296));
    outV.push(k % 4294967296);
  }
  return { u: Uint32Array.from(outU), v: Uint32Array.from(outV) };
}

function fitGlobalGreedyJs(nNodes, xFlat, u, v, model, alpha, threshold, recordTrace = false) {
  const dims = model.dims;
  const stride = model.stride;
  const logAlpha = Math.log(alpha);
  const cutoff = logit(threshold);
  const capacity = 2 * nNodes - 1;
  const trace = [];

  const parents = new Int32Array(capacity).fill(-1);
  const weights = new Float64Array(capacity);
  const counts = new Float64Array(capacity);
  const evidence = new Float64Array(capacity);
  const minCell = new Int32Array(capacity);
  const active = new Uint8Array(capacity);
  const statSlot = new Int32Array(capacity);
  const statsBuf = new Float64Array(nNodes * stride);
  const neighbors = Array.from({ length: nNodes }, () => new Set());

  const leafLgamma = lgamma(1.0);
  let logLeafConst = 0.0;
  for (let i = 0; i < nNodes; i += 1) {
    model.initLeaf(xFlat, i * dims, statsBuf, i * stride);
    const w = logAlpha + leafLgamma + model.logMarginal(1, statsBuf, i * stride);
    weights[i] = w;
    evidence[i] = w;
    counts[i] = 1;
    minCell[i] = i;
    active[i] = 1;
    statSlot[i] = i;
    if (model.leafLogConst) {
      logLeafConst += model.leafLogConst(xFlat, i * dims);
    }
  }

  for (let e = 0; e < u.length; e += 1) {
    neighbors[u[e]].add(v[e]);
    neighbors[v[e]].add(u[e]);
  }

  let edgesScored = 0;
  const scorePair = (a, b) => {
    const lm = model.pairLogMarginal(
      counts[a],
      statsBuf,
      statSlot[a] * stride,
      counts[b],
      statsBuf,
      statSlot[b] * stride,
    );
    const w = logAlpha + lgamma(counts[a] + counts[b]) + lm;
    return w - (evidence[a] + evidence[b]);
  };

  // Exact binary max-heap matching HeapEntry tie-breaking
  const heap = [];
  const higher = (a, b) => {
    if (a.odds !== b.odds) return a.odds > b.odds;
    if (a.minA !== b.minA) return a.minA < b.minA;
    return a.minB < b.minB;
  };
  const pushHeap = (entry) => {
    heap.push(entry);
    let idx = heap.length - 1;
    while (idx > 0) {
      const p = (idx - 1) >> 1;
      if (!higher(heap[idx], heap[p])) break;
      const tmp = heap[p];
      heap[p] = heap[idx];
      heap[idx] = tmp;
      idx = p;
    }
  };
  const popHeap = () => {
    if (heap.length === 0) return null;
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let idx = 0;
      const len = heap.length;
      while (true) {
        const l = 2 * idx + 1;
        const r = l + 1;
        let best = idx;
        if (l < len && higher(heap[l], heap[best])) best = l;
        if (r < len && higher(heap[r], heap[best])) best = r;
        if (best === idx) break;
        const tmp = heap[idx];
        heap[idx] = heap[best];
        heap[best] = tmp;
        idx = best;
      }
    }
    return top;
  };

  for (let e = 0; e < u.length; e += 1) {
    edgesScored += 1;
    const a = u[e];
    const b = v[e];
    const odds = scorePair(a, b);
    if (odds > cutoff) {
      pushHeap({
        odds,
        minA: Math.min(minCell[a], minCell[b]),
        minB: Math.max(minCell[a], minCell[b]),
        a,
        b,
      });
    }
  }

  let used = nNodes;
  while (heap.length > 0) {
    const entry = popHeap();
    const { a, b } = entry;
    if (!active[a] || !active[b]) continue;

    const node = used;
    used += 1;
    parents[a] = node;
    parents[b] = node;
    active[a] = 0;
    active[b] = 0;
    active[node] = 1;

    const cnt = counts[a] + counts[b];
    counts[node] = cnt;
    minCell[node] = Math.min(minCell[a], minCell[b]);

    const sA = statSlot[a] * stride;
    const sB = statSlot[b] * stride;
    statSlot[node] = statSlot[a];
    for (let k = 0; k < stride; k += 1) {
      statsBuf[sA + k] += statsBuf[sB + k];
    }
    model.finalizeMerged(statsBuf, sA);
    const w = logAlpha + lgamma(cnt) + model.logMarginal(cnt, statsBuf, sA);
    weights[node] = w;
    evidence[node] = logSumExp(w, evidence[a] + evidence[b]);

    const nbA = neighbors[a];
    const nbB = neighbors[b];
    neighbors[a] = null;
    neighbors[b] = null;
    nbA.delete(b);
    nbB.delete(a);
    for (const nbr of nbA) {
      neighbors[nbr].delete(a);
      neighbors[nbr].add(node);
    }
    for (const nbr of nbB) {
      neighbors[nbr].delete(b);
      neighbors[nbr].add(node);
    }
    const merged = nbA.size >= nbB.size ? nbA : nbB;
    const other = merged === nbA ? nbB : nbA;
    for (const nbr of other) merged.add(nbr);

    for (const nbr of merged) {
      edgesScored += 1;
      const odds = scorePair(node, nbr);
      if (odds > cutoff) {
        pushHeap({
          odds,
          minA: Math.min(minCell[node], minCell[nbr]),
          minB: Math.max(minCell[node], minCell[nbr]),
          a: node,
          b: nbr,
        });
      }
    }
    neighbors.push(merged);
    if (recordTrace) {
      trace.push({
        kind: "global_greedy",
        step: used - nNodes,
        cutoff,
        winner: { a, b, parentId: node, odds: entry.odds },
        visibleBefore: node,
        visibleAfter: used,
      });
    }
  }

  if (recordTrace) {
    const activeIds = [];
    const blockedEdges = [];
    for (let i = 0; i < used; i += 1) {
      if (active[i]) {
        activeIds.push(i);
        for (const nbr of neighbors[i]) {
          if (i < nbr) {
            blockedEdges.push({ a: i, b: nbr, odds: scorePair(i, nbr), passed: false });
          }
        }
      }
    }
    if (blockedEdges.length > 0) {
      trace.push({
        kind: "stop",
        round: used - nNodes + 1,
        cutoff,
        activeNodeIds: activeIds,
        edges: blockedEdges,
        visibleBefore: used,
      });
    }
  }

  const parentsBuilt = used - nNodes;
  const outParents = parents.slice(0, used);
  let nRoots = 0;
  for (let i = 0; i < used; i += 1) if (outParents[i] < 0) nRoots += 1;

  return {
    nLeaves: nNodes,
    nNodes: used,
    nRoots,
    alphaBuild: alpha,
    logLeafConst,
    nRounds: parentsBuilt,
    stage1Rounds: parentsBuilt,
    edgesScored,
    parentsBuilt,
    levels: parentsBuilt > 0 ? [[nNodes, used]] : [],
    parents: outParents,
    weights: weights.slice(0, used),
    trace,
  };
}

export function fitGraphJs(
  nNodes,
  xFlat,
  uRaw,
  vRaw,
  model,
  { alpha = 1.0, mode = "rosecut", threshold = null, recordTrace = false } = {},
) {
  const { u: cu, v: cv } = canonicalizeEdges(uRaw, vRaw);
  const resolvedThreshold = threshold ?? (mode === "global_greedy" ? 0.5 : 0.0);
  if (mode === "global_greedy") {
    return fitGlobalGreedyJs(nNodes, xFlat, cu, cv, model, alpha, resolvedThreshold, recordTrace);
  }

  let u = cu;
  let v = cv;
  const dims = model.dims;
  const stride = model.stride;
  const logAlpha = Math.log(alpha);
  const capacity = Math.max(1, 2 * nNodes - 1);

  const parents = new Int32Array(capacity).fill(-1);
  const weights = new Float64Array(capacity);
  const levels = [];
  let used = nNodes;

  let statsCurr = new Float64Array(nNodes * stride);
  let countsCurr = new Float64Array(nNodes).fill(1);
  let evidenceCurr = new Float64Array(nNodes);
  let activeCurr = Uint32Array.from({ length: nNodes }, (_, i) => i);

  const leafLgamma = lgamma(1.0);
  let logLeafConst = 0.0;
  for (let i = 0; i < nNodes; i += 1) {
    model.initLeaf(xFlat, i * dims, statsCurr, i * stride);
    const w = logAlpha + leafLgamma + model.logMarginal(1, statsCurr, i * stride);
    weights[i] = w;
    evidenceCurr[i] = w;
    if (model.leafLogConst) {
      logLeafConst += model.leafLogConst(xFlat, i * dims);
    }
  }

  let activeCutoff = logit(resolvedThreshold);
  let inStage1 = activeCutoff > -Infinity;
  let nRounds = 0;
  let stage1Rounds = 0;
  let edgesScored = 0;
  let parentsBuilt = 0;
  const trace = [];

  const compactIsolated = () => {
    const r = activeCurr.length;
    const live = new Uint8Array(r);
    let liveCount = 0;
    for (let e = 0; e < u.length; e += 1) {
      if (!live[u[e]]) {
        live[u[e]] = 1;
        liveCount += 1;
      }
      if (!live[v[e]]) {
        live[v[e]] = 1;
        liveCount += 1;
      }
    }
    if (liveCount === r) return;

    const remap = new Uint32Array(r);
    const nextActive = new Uint32Array(liveCount);
    const nextCounts = new Float64Array(liveCount);
    const nextEvidence = new Float64Array(liveCount);
    const nextStats = new Float64Array(liveCount * stride);
    let kept = 0;
    for (let i = 0; i < r; i += 1) {
      if (live[i]) {
        remap[i] = kept;
        nextActive[kept] = activeCurr[i];
        nextCounts[kept] = countsCurr[i];
        nextEvidence[kept] = evidenceCurr[i];
        nextStats.set(statsCurr.subarray(i * stride, (i + 1) * stride), kept * stride);
        kept += 1;
      }
    }
    for (let e = 0; e < u.length; e += 1) {
      u[e] = remap[u[e]];
      v[e] = remap[v[e]];
    }
    activeCurr = nextActive;
    countsCurr = nextCounts;
    evidenceCurr = nextEvidence;
    statsCurr = nextStats;
  };

  if (u.length > 0) compactIsolated();

  while (u.length > 0) {
    const r = activeCurr.length;
    const m = u.length;
    edgesScored += m;

    // 1. CSR incidence list
    const degrees = new Int32Array(r);
    for (let e = 0; e < m; e += 1) {
      degrees[u[e]] += 1;
      degrees[v[e]] += 1;
    }
    const csrOffsets = new Int32Array(r + 1);
    for (let i = 0; i < r; i += 1) {
      csrOffsets[i + 1] = csrOffsets[i] + degrees[i];
    }
    const cursors = csrOffsets.slice(0, r);
    const csrEdges = new Int32Array(2 * m);
    for (let e = 0; e < m; e += 1) {
      csrEdges[cursors[u[e]]++] = e;
      csrEdges[cursors[v[e]]++] = e;
    }

    // 2. Score all M edges
    const odds = new Float64Array(m);
    for (let e = 0; e < m; e += 1) {
      const ai = u[e];
      const bi = v[e];
      const lm = model.pairLogMarginal(
        countsCurr[ai],
        statsCurr,
        ai * stride,
        countsCurr[bi],
        statsCurr,
        bi * stride,
      );
      const joinW = logAlpha + lgamma(countsCurr[ai] + countsCurr[bi]) + lm;
      odds[e] = joinW - (evidenceCurr[ai] + evidenceCurr[bi]);
    }

    // 3. Best incident edge strictly above activeCutoff (ties -> smallest edge index)
    const selectBest = (cutoff) => {
      const best = new Int32Array(r).fill(-1);
      let any = false;
      for (let x = 0; x < r; x += 1) {
        let bestScore = cutoff;
        let bestE = -1;
        for (let idx = csrOffsets[x]; idx < csrOffsets[x + 1]; idx += 1) {
          const e = csrEdges[idx];
          const sc = odds[e];
          if (sc > bestScore || (sc === bestScore && bestE !== -1 && e < bestE)) {
            bestScore = sc;
            bestE = e;
          }
        }
        if (bestE !== -1) any = true;
        best[x] = bestE;
      }
      return { best, any };
    };

    let { best: bestEdge, any } = selectBest(activeCutoff);
    let stageSwitch = false;
    if (!any) {
      if (inStage1) {
        inStage1 = false;
        stageSwitch = true;
        activeCutoff = -Infinity;
        ({ best: bestEdge, any } = selectBest(activeCutoff));
        if (!any) break;
      } else {
        break;
      }
    }

    nRounds += 1;
    if (inStage1) stage1Rounds += 1;
    const roundCutoff = activeCutoff;
    const activeSnap = recordTrace ? Array.from(activeCurr) : null;

    // 4. Union-Find (root = minimum active index)
    const uf = Int32Array.from({ length: r }, (_, i) => i);
    const find = (x) => {
      let cur = x;
      while (uf[cur] !== cur) {
        uf[cur] = uf[uf[cur]];
        cur = uf[cur];
      }
      return cur;
    };
    for (let i = 0; i < r; i += 1) {
      const e = bestEdge[i];
      if (e >= 0) {
        const ra = find(u[e]);
        const rb = find(v[e]);
        if (ra !== rb) {
          if (ra < rb) uf[rb] = ra;
          else uf[ra] = rb;
        }
      }
    }

    const compRoot = new Int32Array(r);
    const isRoot = new Uint8Array(r);
    for (let i = 0; i < r; i += 1) {
      const rt = find(i);
      compRoot[i] = rt;
      isRoot[rt] = 1;
    }

    // 5. Assign deterministic group IDs
    const rootToGroup = new Int32Array(r);
    let g = 0;
    for (let i = 0; i < r; i += 1) {
      if (isRoot[i]) {
        rootToGroup[i] = g;
        g += 1;
      }
    }
    const groupOf = new Int32Array(r);
    const groupChildren = Array.from({ length: g }, () => []);
    for (let i = 0; i < r; i += 1) {
      const gid = rootToGroup[compRoot[i]];
      groupOf[i] = gid;
      groupChildren[gid].push(i);
    }

    const firstNew = used;
    const groupNodeId = new Uint32Array(g);
    let nextNew = firstNew;
    for (let gid = 0; gid < g; gid += 1) {
      const ch = groupChildren[gid];
      if (ch.length >= 2) {
        groupNodeId[gid] = nextNew;
        for (let k = 0; k < ch.length; k += 1) {
          parents[activeCurr[ch[k]]] = nextNew;
        }
        nextNew += 1;
      } else {
        groupNodeId[gid] = activeCurr[ch[0]];
      }
    }
    const newParents = nextNew - firstNew;
    parentsBuilt += newParents;
    if (newParents > 0) levels.push([firstNew, nextNew]);
    used = nextNew;

    if (recordTrace) {
      const traceEdges = Array.from({ length: m }, (_, e) => ({
        a: activeSnap[u[e]],
        b: activeSnap[v[e]],
        odds: odds[e],
        passed: odds[e] > roundCutoff,
      }));
      const pointers = [];
      for (let i = 0; i < r; i += 1) {
        const e = bestEdge[i];
        if (e >= 0) {
          const from = activeSnap[i];
          const ea = activeSnap[u[e]];
          const eb = activeSnap[v[e]];
          const to = ea === from ? eb : ea;
          pointers.push({ from, to, edgeIdx: e, odds: odds[e] });
        }
      }
      const newParentList = [];
      for (let gid = 0; gid < g; gid += 1) {
        const ch = groupChildren[gid];
        if (ch.length >= 2) {
          newParentList.push({
            parentId: groupNodeId[gid],
            children: ch.map((idx) => activeSnap[idx]),
          });
        }
      }
      trace.push({
        kind: "parallel",
        round: nRounds,
        stage: inStage1 ? 1 : resolvedThreshold > 0 ? 2 : 1,
        stageSwitch,
        cutoff: roundCutoff,
        activeNodeIds: activeSnap,
        edges: traceEdges,
        pointers,
        newParents: newParentList,
        visibleBefore: firstNew,
        visibleAfter: nextNew,
      });
    }

    // 6. Reduce sufficient statistics
    const statsNext = new Float64Array(g * stride);
    const countsNext = new Float64Array(g);
    const evidenceNext = new Float64Array(g);
    for (let gid = 0; gid < g; gid += 1) {
      const ch = groupChildren[gid];
      if (ch.length === 1) {
        const c = ch[0];
        statsNext.set(statsCurr.subarray(c * stride, (c + 1) * stride), gid * stride);
        countsNext[gid] = countsCurr[c];
        evidenceNext[gid] = evidenceCurr[c];
      } else {
        let cnt = 0;
        let childZSum = 0.0;
        const outOff = gid * stride;
        for (let idx = 0; idx < ch.length; idx += 1) {
          const c = ch[idx];
          cnt += countsCurr[c];
          childZSum += evidenceCurr[c];
          const cOff = c * stride;
          for (let k = 0; k < stride; k += 1) {
            statsNext[outOff + k] += statsCurr[cOff + k];
          }
        }
        model.finalizeMerged(statsNext, outOff);
        const w = logAlpha + lgamma(cnt) + model.logMarginal(cnt, statsNext, outOff);
        weights[groupNodeId[gid]] = w;
        countsNext[gid] = cnt;
        evidenceNext[gid] = logSumExp(w, childZSum);
      }
    }

    const nextEdges = redirectEdges(u, v, groupOf);
    u = nextEdges.u;
    v = nextEdges.v;
    statsCurr = statsNext;
    countsCurr = countsNext;
    evidenceCurr = evidenceNext;
    activeCurr = groupNodeId;
    if (u.length > 0) compactIsolated();
  }

  const outParents = parents.slice(0, used);
  let nRoots = 0;
  for (let i = 0; i < used; i += 1) if (outParents[i] < 0) nRoots += 1;

  return {
    nLeaves: nNodes,
    nNodes: used,
    nRoots,
    alphaBuild: alpha,
    logLeafConst,
    nRounds,
    stage1Rounds,
    edgesScored,
    parentsBuilt,
    levels,
    parents: outParents,
    weights: weights.slice(0, used),
    trace,
  };
}
