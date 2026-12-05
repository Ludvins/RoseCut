import {
  adjustedRandIndex,
  bestCutLogAlpha,
  cutK,
  cutPath,
  decodeInt32Base64,
  decodeUint16Base64,
  decodeUint8Base64,
  hydrateHierarchy,
  majorityPurity,
} from "./rosecut-cut.js?v=14";
import {
  buildKnnGraphJs,
  fitGraphJs,
  flattenPoints,
  makeGaussianModel,
  makeNigModel,
  safeStandardize,
} from "./rosecut-engine.js?v=14";

const PALETTE = [
  "#146b52",
  "#c87a2b",
  "#2e6f95",
  "#9e4770",
  "#5a8f29",
  "#6b5b95",
  "#d1495b",
  "#00798c",
  "#b5651d",
  "#3d5a80",
  "#7b2cbf",
  "#2a9d8f",
  "#e76f51",
  "#457b9d",
  "#8ac926",
  "#bc4749",
];

function hexToRgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

const PALETTE_RGB = PALETTE.map(hexToRgb);

function colorForCluster(cid) {
  if (cid < PALETTE.length) return PALETTE[cid];
  const hue = (cid * 137.508) % 360;
  return `hsl(${hue.toFixed(1)}, 56%, 44%)`;
}

function rgbForCluster(cid) {
  if (cid < PALETTE_RGB.length) return PALETTE_RGB[cid];
  const h = ((cid * 137.508) % 360) / 360;
  const s = 0.56;
  const l = 0.48;
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  const hue2rgb = (t) => {
    let tt = t;
    if (tt < 0) tt += 1;
    if (tt > 1) tt -= 1;
    if (tt < 1 / 6) return p + (q - p) * 6 * tt;
    if (tt < 1 / 2) return q;
    if (tt < 2 / 3) return p + (q - p) * (2 / 3 - tt) * 6;
    return p;
  };
  return [
    Math.round(hue2rgb(h + 1 / 3) * 255),
    Math.round(hue2rgb(h) * 255),
    Math.round(hue2rgb(h - 1 / 3) * 255),
  ];
}

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (text !== null) {
    el.textContent = text;
  }
  return el;
}

function renderMath(root = document) {
  if (typeof window.katex === "undefined") return;
  root.querySelectorAll(".math[data-tex]").forEach((el) => {
    const tex = el.dataset.tex;
    if (!tex || el.dataset.renderedTex === tex) return;
    try {
      window.katex.render(tex, el, { throwOnError: false, strict: false });
      el.dataset.renderedTex = tex;
    } catch {
      // Fallback HTML inside the element stays intact cleanly.
    }
  });
}

function setMathNode(el, tex, htmlFallback) {
  el.classList.add("math");
  el.dataset.tex = tex;
  delete el.dataset.renderedTex;
  el.innerHTML = htmlFallback;
  renderMath(el.parentElement || el);
}

function fmtNum(val) {
  if (val >= 100) return val.toFixed(0);
  if (val >= 10) return val.toFixed(1);
  if (val >= 0.1) return val.toFixed(2);
  return val.toFixed(3);
}

function fmtAlphaHtml(logAlpha) {
  if (Math.abs(logAlpha) < 1e-6) return "1.00";
  if (logAlpha >= -4.6 && logAlpha <= 6.9) {
    return fmtNum(Math.exp(logAlpha));
  }
  return `<i>e</i><sup>${logAlpha.toFixed(1)}</sup>`;
}

function fmtAlphaTex(logAlpha) {
  if (Math.abs(logAlpha) < 1e-6) return "1.00";
  if (logAlpha >= -4.6 && logAlpha <= 6.9) {
    return fmtNum(Math.exp(logAlpha));
  }
  return `e^{${logAlpha.toFixed(1)}}`;
}

function makeChips(container, items) {
  container.innerHTML = "";
  for (const item of items) {
    const span = document.createElement("span");
    span.className = `metric-chip${item.highlight ? " highlight" : ""}`;
    span.innerHTML = `${item.label}: <strong>${item.value}</strong>`;
    container.appendChild(span);
  }
}

function bindCopy(btn, getText) {
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(getText());
      const prev = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => {
        btn.textContent = prev;
      }, 1200);
    } catch {
      btn.textContent = "Copy failed";
    }
  });
}

// =========================================================================
// Section 1: Contraction & Rose-Tree Explorer (Build -> Cut + 5 Hyperparams)
// =========================================================================
function initContraction(data) {
  const presets = data.contraction;
  const presetOrder = Object.keys(presets);
  const modeOrder = ["rosecut", "global_greedy"];
  const MODE_LABELS = {
    rosecut: "RoseCut",
    global_greedy: "Global Greedy",
  };

  const DEFAULTS = {
    logAlpha: 0,
    threshold: 0.0,
    log10Var: 0, // 10^0 = 1.0
    log10PriorVar: Math.log10(144), // 144.0
    priorMean: 0,
  };

  const state = {
    presetKey: presetOrder[0],
    mode: "rosecut",
    step: 0,
    logAlpha: DEFAULTS.logAlpha,
    alphaLo: -180,
    alphaHi: 30,
    threshold: DEFAULTS.threshold,
    log10Var: DEFAULTS.log10Var,
    log10PriorVar: DEFAULTS.log10PriorVar,
    priorMean: DEFAULTS.priorMean,
    timer: null,
  };

  const presetPills = document.getElementById("c-preset-pills");
  const modePills = document.getElementById("c-mode-pills");
  const stepSlider = document.getElementById("c-step-slider");
  const stepCaption = document.getElementById("c-step-caption");
  const phaseBadge = document.getElementById("c-phase-badge");
  const phaseTitle = document.getElementById("c-phase-title");
  const phaseDesc = document.getElementById("c-phase-desc");
  const legendEl = document.getElementById("c-legend");
  const alphaSlider = document.getElementById("c-alpha-slider");
  const alphaVal = document.getElementById("c-alpha-val");
  const threshCard = document.getElementById("c-thresh-card");
  const threshSlider = document.getElementById("c-thresh-slider");
  const threshVal = document.getElementById("c-thresh-val");
  const threshHelp = document.getElementById("c-thresh-help");
  const varSlider = document.getElementById("c-var-slider");
  const varVal = document.getElementById("c-var-val");
  const pvarSlider = document.getElementById("c-pvar-slider");
  const pvarVal = document.getElementById("c-pvar-val");
  const mu0Slider = document.getElementById("c-mu0-slider");
  const mu0Val = document.getElementById("c-mu0-val");
  const svg = document.getElementById("c-tree-svg");
  const note = document.getElementById("c-note");
  const metrics = document.getElementById("c-metrics");
  const playBtn = document.getElementById("c-play");
  const jumpBtns = Array.from(document.querySelectorAll("[data-c-jump]"));

  let activeTree = null;
  let stepPlan = [];
  let treeDirty = true;
  let alphaRangeDirty = true;
  let jumpTargetOnBuild = "cut_final"; // "cut_final" | "keep_phase"

  function buildStepPlan(tree) {
    const plan = [{ type: "setup" }];
    for (const tr of tree.trace) {
      if (tr.kind === "parallel") {
        plan.push({ type: "build_point", tr });
        plan.push({ type: "build_contract", tr });
      } else if (tr.kind === "stop") {
        plan.push({ type: "build_stop", tr });
      } else if (tr.kind === "global_greedy") {
        plan.push({ type: "greedy_merge", tr });
      }
    }
    plan.push({ type: "cut_dp" });
    plan.push({ type: "cut_final" });
    return plan;
  }

  function rebuildTree() {
    const preset = presets[state.presetKey];
    const n = preset.values.length;
    const xFlat = Float64Array.from(preset.values);
    const u = Uint32Array.from({ length: n - 1 }, (_, i) => i);
    const v = Uint32Array.from({ length: n - 1 }, (_, i) => i + 1);

    const variance = 10 ** state.log10Var;
    const priorVar = 10 ** state.log10PriorVar;
    const buildAlpha = Math.exp(Math.max(-500, Math.min(500, state.logAlpha)));

    const model = makeGaussianModel(1, variance, priorVar, state.priorMean);
    activeTree = fitGraphJs(n, xFlat, u, v, model, {
      alpha: buildAlpha,
      mode: state.mode,
      threshold: state.threshold,
      recordTrace: true,
    });
    if (alphaRangeDirty) {
      const p = cutPath(activeTree, 32, 0.25);
      state.alphaLo = Math.max(-500, p[0].logAlpha);
      state.alphaHi = Math.min(500, p[p.length - 1].logAlpha);
      alphaSlider.min = String(state.alphaLo);
      alphaSlider.max = String(state.alphaHi);
      alphaSlider.step = state.alphaHi - state.alphaLo > 200 ? "1" : "0.5";
      state.logAlpha = Math.max(state.alphaLo, Math.min(state.alphaHi, state.logAlpha));
      alphaSlider.value = String(state.logAlpha);
      setMathNode(alphaVal, fmtAlphaTex(state.logAlpha), fmtAlphaHtml(state.logAlpha));
      alphaRangeDirty = false;
    }
    stepPlan = buildStepPlan(activeTree);
    treeDirty = false;
    if (jumpTargetOnBuild === "cut_final") {
      state.step = stepPlan.length - 1;
    } else if (jumpTargetOnBuild === "build_first") {
      state.step = Math.min(1, stepPlan.length - 1);
    }
    jumpTargetOnBuild = "keep";
  }

  function renderPills() {
    presetPills.querySelectorAll(".pill").forEach((el) => el.remove());
    for (const key of presetOrder) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pill${state.presetKey === key ? " active" : ""}`;
      btn.textContent = presets[key].title;
      btn.addEventListener("click", () => {
        stopPlay();
        state.presetKey = key;
        treeDirty = true;
        alphaRangeDirty = true;
        jumpTargetOnBuild = "cut_final";
        renderAll();
      });
      presetPills.appendChild(btn);
    }

    modePills.querySelectorAll(".pill").forEach((el) => el.remove());
    for (const m of modeOrder) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pill${state.mode === m ? " active" : ""}`;
      btn.textContent = MODE_LABELS[m] || m;
      btn.addEventListener("click", () => {
        stopPlay();
        state.mode = m;
        state.threshold = m === "rosecut" ? 0.0 : 0.5;
        treeDirty = true;
        alphaRangeDirty = true;
        jumpTargetOnBuild = "cut_final";
        renderAll();
      });
      modePills.appendChild(btn);
    }
  }

  function stopPlay() {
    if (state.timer !== null) {
      clearInterval(state.timer);
      state.timer = null;
      playBtn.textContent = "▶ Watch Build → Cut";
    }
  }

  function syncParamReadouts() {
    const variance = 10 ** state.log10Var;
    const priorVar = 10 ** state.log10PriorVar;

    alphaSlider.value = String(Math.max(state.alphaLo, Math.min(state.alphaHi, state.logAlpha)));
    setMathNode(alphaVal, fmtAlphaTex(state.logAlpha), fmtAlphaHtml(state.logAlpha));

    threshCard.classList.remove("is-disabled");
    threshSlider.disabled = false;
    threshSlider.value = String(state.threshold);
    threshVal.textContent = state.threshold.toFixed(2);
    if (state.mode === "rosecut") {
      if (state.threshold <= 0) {
        threshHelp.innerHTML =
          'Unconditional (<span class="math" data-tex="t = 0"><i>t</i> = 0</span>): <span class="math" data-tex="\\le \\lceil \\log_2 N \\rceil">≤ ⌈log<sub>2</sub> <i>N</i>⌉</span> rounds.';
      } else {
        threshHelp.innerHTML =
          'Warm-start <span class="math" data-tex="r > t"><i>r</i> &gt; <i>t</i></span>, then finishes to 1 root.';
      }
    } else {
      threshHelp.innerHTML =
        'Stops when max edge <span class="math" data-tex="r \\le t"><i>r</i> ≤ <i>t</i></span> (<span class="mono">0</span> = full tree).';
    }
    renderMath(threshHelp);

    varSlider.value = String(state.log10Var);
    varVal.textContent = fmtNum(variance);

    pvarSlider.value = String(state.log10PriorVar);
    pvarVal.textContent = fmtNum(priorVar);

    mu0Slider.value = String(state.priorMean);
    mu0Val.textContent = state.priorMean.toFixed(1);
  }

  function nodeName(nid, leafSpan, preset) {
    const [lo, hi] = leafSpan[nid];
    if (lo === hi) return preset.labels[lo];
    return `${preset.labels[lo]}..${preset.labels[hi]}`;
  }

  function updatePhaseBannerAndLegend(stepObj, preset, tree, leafSpan, cut) {
    const t = stepObj.type;
    jumpBtns.forEach((btn) => {
      const target = btn.dataset.cJump;
      const active =
        target === t ||
        (target === "build" &&
          (t === "build_point" || t === "build_contract" || t === "build_stop" || t === "greedy_merge"));
      btn.classList.toggle("btn-primary", active);
    });

    if (t === "setup") {
      phaseBadge.className = "phase-badge setup";
      phaseBadge.textContent = "Step 0 · Setup";
      phaseTitle.textContent = `Initial Graph (${tree.nLeaves} Singleton Regions)`;
      phaseDesc.innerHTML =
        `Each leaf starts as its own cluster (<span class="math" data-tex="W_i = Z_i"><i>W</i><sub><i>i</i></sub> = <i>Z</i><sub><i>i</i></sub></span>) connected along ${tree.nLeaves - 1} undirected neighbor edges. Nothing is colored or merged yet.`;
      legendEl.innerHTML = `
        <span class="legend-item"><span class="legend-swatch" style="background:#33544b;border-color:#33544b"></span>Initial singleton leaf</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#ffffff;border-color:#93a69e"></span>Neighbor graph edge</span>`;
      renderMath(phaseDesc);
      return;
    }

    if (t === "build_point") {
      const tr = stepObj.tr;
      const stageNote =
        state.mode === "rosecut" && state.threshold > 0
          ? tr.stageSwitch
            ? " (Stage 2: t → 0 unconditional)"
            : ` (Stage ${tr.stage}: r > t)`
          : "";
      phaseBadge.className = "phase-badge build";
      phaseBadge.textContent = `Phase 1 · Build${stageNote}`;
      phaseTitle.textContent = `Round ${tr.round}: Score Edges & Point to Best Neighbor`;
      const nPass = tr.edges.filter((e) => e.passed).length;
      const cutoffStr =
        tr.cutoff === -Infinity
          ? "t = 0\\text{ (unconditional)}"
          : `t = ${state.threshold.toFixed(2)}\\;(\\rho > ${tr.cutoff.toFixed(2)})`;
      phaseDesc.innerHTML =
        `Scored ${tr.edges.length} frontier edge${tr.edges.length === 1 ? "" : "s"} (<span class="math" data-tex="\\rho = \\log W_{\\cup} - \\log(Z_A Z_B)"><i>ρ</i> = log <i>W</i><sub>∪</sub> − log(<i>Z</i><sub><i>A</i></sub><i>Z</i><sub><i>B</i></sub>)</span>): ${nPass}/${tr.edges.length} exceed <span class="math" data-tex="${cutoffStr}"><i>t</i> = ${tr.cutoff === -Infinity ? "0 (unconditional)" : state.threshold.toFixed(2)}</span>. Each active node fires an arrow along its highest-scoring edge.`;
      legendEl.innerHTML = `
        <span class="legend-item"><span class="legend-swatch" style="background:#e4f2f6;border-color:#15596e"></span>Active frontier region</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#146b52;border-color:#146b52"></span>Best-neighbor pointer (<span class="math" data-tex="\\rho > 0"><i>ρ</i> &gt; 0</span>)</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#c87a2b;border-color:#c87a2b"></span>Unconditional pointer (<span class="math" data-tex="\\rho \\le 0"><i>ρ</i> ≤ 0</span>)</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#eef3f1;border-color:#93a69e"></span>Blocked / non-best edge</span>`;
      renderMath(phaseDesc);
      renderMath(legendEl);
      return;
    }

    if (t === "build_contract") {
      const tr = stepObj.tr;
      const mergedNames = tr.newParents
        .map((np) => {
          const chNames = np.children.map((c) => nodeName(c, leafSpan, preset)).join("+");
          return `${nodeName(np.parentId, leafSpan, preset)} (${chNames})`;
        })
        .slice(0, 6)
        .join(", ");
      const suffix = tr.newParents.length > 6 ? `, +${tr.newParents.length - 6} more` : "";
      phaseBadge.className = "phase-badge build";
      phaseBadge.textContent = "Phase 1 · Build";
      phaseTitle.textContent = `Round ${tr.round}: Contract Connected Components into Rose Nodes`;
      phaseDesc.textContent = `Union-Find collapses every connected component of pointer arrows concurrently into ${tr.newParents.length} new parent node${tr.newParents.length === 1 ? "" : "s"}: ${mergedNames}${suffix}.`;
      legendEl.innerHTML = `
        <span class="legend-item"><span class="legend-swatch" style="background:#ddf2ec;border-color:#0f766e"></span>Newly formed parent in this round</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#eef3f1;border-color:#6a7e77"></span>Previously contracted node (retained)</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#33544b;border-color:#33544b"></span>Leaf (cut not run yet)</span>`;
      return;
    }

    if (t === "build_stop") {
      const tr = stepObj.tr;
      phaseBadge.className = "phase-badge build";
      phaseBadge.textContent = "Phase 1 · Build Halts";
      phaseTitle.textContent = `Stopped at Threshold t = ${state.threshold.toFixed(2)}`;
      phaseDesc.innerHTML =
        `All ${tr.edges.length} remaining frontier edge${tr.edges.length === 1 ? "" : "s"} fall below <span class="math" data-tex="\\rho \\le \\operatorname{logit}(${state.threshold.toFixed(2)}) = ${tr.cutoff.toFixed(2)}"><i>ρ</i> ≤ logit(<i>t</i>)</span>, leaving ${tree.nRoots} disconnected root trees.`;
      legendEl.innerHTML = `
        <span class="legend-item"><span class="legend-swatch" style="background:#e4f2f6;border-color:#15596e"></span>Final root in forest</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#fdecec;border-color:#b91c1c"></span>Edge blocked by threshold <span class="math" data-tex="r \\le t"><i>r</i> ≤ <i>t</i></span></span>`;
      renderMath(phaseDesc);
      renderMath(legendEl);
      return;
    }

    if (t === "greedy_merge") {
      const tr = stepObj.tr;
      const w = tr.winner;
      phaseBadge.className = "phase-badge build";
      phaseBadge.textContent = "Phase 1 · Global Greedy";
      phaseTitle.textContent = `Merge ${tr.step} of ${tree.parentsBuilt}: Pair ${nodeName(w.a, leafSpan, preset)} + ${nodeName(w.b, leafSpan, preset)}`;
      phaseDesc.innerHTML =
        `Serial max-heap picks the single highest-scoring edge (<span class="math" data-tex="\\rho = ${w.odds >= 0 ? "+" : ""}${w.odds.toFixed(2)}"><i>ρ</i> = ${w.odds.toFixed(2)}</span>), forming binary parent ${nodeName(w.parentId, leafSpan, preset)} and rescoring its neighbors.`;
      legendEl.innerHTML = `
        <span class="legend-item"><span class="legend-swatch" style="background:#ddf2ec;border-color:#0f766e"></span>New binary merge parent</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#eef3f1;border-color:#6a7e77"></span>Earlier merge node</span>`;
      renderMath(phaseDesc);
      return;
    }

    if (t === "cut_dp") {
      phaseBadge.className = "phase-badge cut-dp";
      phaseBadge.textContent = "Phase 2 · Cut (1/2)";
      phaseTitle.textContent = "Bottom-Up DP Scoring on Saved Tree";
      phaseDesc.innerHTML =
        `Walking bottom-up, every internal node compares keeping one cluster (<span class="math" data-tex="W"><i>W</i></span>) against splitting into its children (<span class="math" data-tex="\\sum Z_{\\text{child}}">∑ <i>Z</i><sub>child</sub></span>) and stores margin <span class="math" data-tex="\\Delta = W - \\sum Z_{\\text{child}}"><i>Δ</i> = <i>W</i> − ∑ <i>Z</i><sub>child</sub></span>.`;
      legendEl.innerHTML = `
        <span class="legend-item"><span class="legend-swatch" style="background:#e3f4ec;border-color:#146b52"></span>Prefers keep (<span class="math" data-tex="W \\ge \\sum Z_{\\text{child}}"><i>W</i> ≥ ∑ <i>Z</i><sub>child</sub></span>)</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#fdf3e7;border-color:#c87a2b"></span>Prefers split (<span class="math" data-tex="W < \\sum Z_{\\text{child}}"><i>W</i> &lt; ∑ <i>Z</i><sub>child</sub></span>)</span>`;
      renderMath(phaseDesc);
      renderMath(legendEl);
      return;
    }

    // cut_final
    const keptNames = [];
    for (let i = 0; i < tree.nNodes; i += 1) {
      if (cut.owner[i] === i) keptNames.push(nodeName(i, leafSpan, preset));
    }
    phaseBadge.className = "phase-badge cut";
    phaseBadge.textContent = "Phase 2 · Cut (2/2)";
    phaseTitle.textContent = `Top-Down Final Cut → ${cut.nClusters} Cluster${cut.nClusters === 1 ? "" : "s"}`;
    phaseDesc.textContent = `Starting from ${tree.nRoots === 1 ? "the root" : `${tree.nRoots} roots`}, open every amber ancestor and stop at the highest green node: ${keptNames.join(", ")}.`;
    legendEl.innerHTML = `
      <span class="legend-item"><span class="legend-swatch" style="background:#e3f4ec;border-color:#146b52"></span>Kept cluster root</span>
      <span class="legend-item"><span class="legend-swatch" style="background:#fdf3e7;border-color:#c87a2b"></span>Opened ancestor (<span class="math" data-tex="W < \\sum Z_{\\text{child}}"><i>W</i> &lt; ∑ <i>Z</i><sub>child</sub></span>)</span>
      <span class="legend-item"><span class="legend-swatch" style="background:#f3f6f4;border-color:#b8c7bf"></span>Swallowed descendant inside a kept root</span>`;
    renderMath(legendEl);
  }

  function renderAll() {
    renderPills();
    syncParamReadouts();
    if (treeDirty || !activeTree) rebuildTree();

    const preset = presets[state.presetKey];
    const tree = activeTree;
    const n = tree.nLeaves;
    const totalIdx = stepPlan.length - 1;
    state.step = Math.max(0, Math.min(totalIdx, state.step));

    stepSlider.max = String(totalIdx);
    stepSlider.value = String(state.step);
    const stepObj = stepPlan[state.step];

    // Precompute tree geometry arrays once for both banner names and SVG drawing.
    const children = Array.from({ length: tree.nNodes }, () => []);
    for (let i = 0; i < tree.nNodes; i += 1) {
      const p = tree.parents[i];
      if (p >= 0) children[p].push(i);
    }
    const depth = new Int32Array(tree.nNodes);
    const leafSpan = Array.from({ length: tree.nNodes }, (_, i) => (i < n ? [i, i] : [n, -1]));
    for (let lv = 0; lv < tree.levels.length; lv += 1) {
      const [s, e] = tree.levels[lv];
      for (let nid = s; nid < e; nid += 1) {
        let maxD = 0;
        let lo = n;
        let hi = -1;
        for (const ch of children[nid]) {
          if (depth[ch] > maxD) maxD = depth[ch];
          if (leafSpan[ch][0] < lo) lo = leafSpan[ch][0];
          if (leafSpan[ch][1] > hi) hi = leafSpan[ch][1];
        }
        depth[nid] = maxD + 1;
        leafSpan[nid] = [lo, hi];
      }
    }

    stepCaption.textContent = `Step ${state.step}/${totalIdx}`;
    const cut = bestCutLogAlpha(tree, state.logAlpha, true);
    const ari = adjustedRandIndex(preset.truth, cut.labels);

    updatePhaseBannerAndLegend(stepObj, preset, tree, leafSpan, cut);
    drawRoseTree(svg, preset, tree, children, depth, leafSpan, stepObj, cut);

    note.className = `note-box${state.mode === "rosecut" && state.threshold > 0 ? " amber" : ""}`;
    note.textContent = preset.description;

    const metricsReady = stepObj.type === "cut_final" || stepObj.type === "cut_dp";
    makeChips(metrics, [
      { label: "Final Cut Clusters", value: String(cut.nClusters), highlight: metricsReady },
      { label: "ARI vs. Truth", value: ari.toFixed(3), highlight: metricsReady && ari > 0.99 },
      { label: "Rounds", value: String(tree.nRounds) },
      { label: "Edges Scored", value: tree.edgesScored.toLocaleString() },
      { label: "Roots", value: String(tree.nRoots) },
      { label: "Log Score", value: cut.logScore.toFixed(2) },
    ]);
  }

  function drawRoseTree(svgNode, preset, tree, children, depth, leafSpan, stepObj, cut) {
    svgNode.innerHTML = "";
    const W = 980;
    const padX = 48;
    const n = tree.nLeaves;
    const t = stepObj.type;

    let maxDepth = 1;
    for (let i = 0; i < tree.nNodes; i += 1) {
      if (depth[i] > maxDepth) maxDepth = depth[i];
    }

    const leafY = 365;
    const topY = 66;
    const ySpan = leafY - topY;
    const stepX = n > 1 ? (W - 2 * padX) / (n - 1) : 0;

    const posX = new Float64Array(tree.nNodes);
    const posY = new Float64Array(tree.nNodes);
    for (let i = 0; i < n; i += 1) {
      posX[i] = padX + i * stepX;
      posY[i] = leafY;
    }
    for (let i = n; i < tree.nNodes; i += 1) {
      const [lo, hi] = leafSpan[i];
      posX[i] = 0.5 * (posX[lo] + posX[hi]);
      posY[i] = leafY - (depth[i] / maxDepth) * ySpan;
    }

    // Arrowhead markers for Score & Point step
    const defs = svgEl("defs");
    for (const [id, fill] of [
      ["arrow-teal", "#146b52"],
      ["arrow-amber", "#c87a2b"],
    ]) {
      const marker = svgEl("marker", {
        id,
        viewBox: "0 0 10 10",
        refX: 8,
        refY: 5,
        markerWidth: 6.5,
        markerHeight: 6.5,
        orient: "auto-start-reverse",
      });
      marker.appendChild(svgEl("path", { d: "M 0 1.5 L 8.5 5 L 0 8.5 z", fill }));
      defs.appendChild(marker);
    }
    svgNode.appendChild(defs);

    const visibleLimit =
      t === "setup"
        ? n
        : t === "build_point" || t === "build_stop"
          ? stepObj.tr.visibleBefore
          : t === "build_contract" || t === "greedy_merge"
            ? stepObj.tr.visibleAfter
            : tree.nNodes;

    const newParentSet = new Set();
    if (t === "build_contract") {
      for (const np of stepObj.tr.newParents) newParentSet.add(np.parentId);
    } else if (t === "greedy_merge") {
      newParentSet.add(stepObj.tr.winner.parentId);
    }
    const activeSet = new Set();
    if (t === "build_point" || t === "build_stop") {
      for (const id of stepObj.tr.activeNodeIds) activeSet.add(id);
    }

    // 1. Tree structural connectors up to visibleLimit
    const treeEdgesGroup = svgEl("g");
    for (let pid = n; pid < visibleLimit; pid += 1) {
      for (const ch of children[pid]) {
        let stroke = "#8fa29b";
        let width = 1.6;
        let dash = "none";
        let opacity = 0.9;

        if (t === "build_contract" || t === "greedy_merge") {
          if (newParentSet.has(pid)) {
            stroke = "#0f766e";
            width = 2.5;
          } else {
            stroke = "#b6c4be";
            width = 1.4;
          }
        } else if (t === "build_point" || t === "build_stop") {
          stroke = "#b6c4be";
          width = 1.4;
          opacity = 0.85;
        } else if (t === "cut_dp") {
          stroke = cut.keep[pid] ? "#146b52" : "#c87a2b";
          width = 1.7;
          dash = cut.keep[pid] ? "none" : "4,3";
        } else if (t === "cut_final") {
          const isKeptOwner = cut.owner[pid] === pid;
          const underKept = cut.owner[pid] >= 0 && cut.owner[pid] !== pid;
          stroke = underKept ? "#c4d0ca" : isKeptOwner ? "#146b52" : "#c87a2b";
          width = underKept ? 1.3 : 2.2;
          dash = !isKeptOwner && !underKept ? "4,3" : "none";
          opacity = underKept ? 0.65 : 0.95;
        }

        treeEdgesGroup.appendChild(
          svgEl("path", {
            d: `M ${posX[ch]} ${posY[ch]} C ${posX[ch]} ${(posY[ch] + posY[pid]) * 0.5}, ${posX[pid]} ${(posY[ch] + posY[pid]) * 0.5}, ${posX[pid]} ${posY[pid]}`,
            fill: "none",
            stroke,
            "stroke-width": width,
            "stroke-dasharray": dash,
            opacity,
          }),
        );
      }
    }
    svgNode.appendChild(treeEdgesGroup);

    // 2. Frontier graph edges, log-odds pills & directional pointer arrows
    const frontierOverlay = svgEl("g");
    const drawFrontierArcs = (edgesList, { stopMode = false, setupMode = false } = {}) => {
      for (let idx = 0; idx < edgesList.length; idx += 1) {
        const edge = edgesList[idx];
        const x1 = posX[edge.a];
        const y1 = posY[edge.a];
        const x2 = posX[edge.b];
        const y2 = posY[edge.b];
        const midX = 0.5 * (x1 + x2);
        const midY = 0.5 * (y1 + y2);
        const lift = setupMode
          ? 20
          : (idx % 2 === 0 ? 28 : 44) * (Math.abs(x2 - x1) > 180 ? 0.9 : 1.0);
        const ctrlY = Math.max(16, Math.min(y1, y2) - 2 * lift);
        const apexY = 0.5 * midY + 0.5 * ctrlY;

        let stroke = "#9aaea6";
        let dash = "none";
        let width = 1.5;
        if (stopMode) {
          stroke = "#b91c1c";
          dash = "4,3";
          width = 1.8;
        } else if (!setupMode) {
          stroke = edge.passed ? "#8bb6aa" : "#c6d0cc";
          dash = edge.passed ? "none" : "3,3";
          width = edge.passed ? 1.6 : 1.2;
        }

        frontierOverlay.appendChild(
          svgEl("path", {
            d: `M ${x1} ${y1} Q ${midX} ${ctrlY} ${x2} ${y2}`,
            fill: "none",
            stroke,
            "stroke-width": width,
            "stroke-dasharray": dash,
          }),
        );

        if (!setupMode) {
          const valStr = `${edge.odds >= 0 ? "+" : "−"}${Math.abs(edge.odds).toFixed(1)}`;
          const pillW = 36;
          const pillH = 15;
          const pillColor = stopMode
            ? "#b91c1c"
            : edge.odds > 0
              ? "#146b52"
              : edge.passed
                ? "#965616"
                : "#6e7f78";
          const pillBg = stopMode ? "#fef2f2" : edge.passed ? "#ffffff" : "#f5f7f6";
          frontierOverlay.appendChild(
            svgEl("rect", {
              x: midX - pillW / 2,
              y: apexY - pillH / 2,
              width: pillW,
              height: pillH,
              rx: 7.5,
              fill: pillBg,
              stroke: pillColor,
              "stroke-width": 1,
            }),
          );
          frontierOverlay.appendChild(
            svgEl(
              "text",
              {
                x: midX,
                y: apexY + 3.5,
                "text-anchor": "middle",
                "font-size": 9.5,
                "font-weight": 600,
                "font-family": "STIX Two Text, Georgia, serif",
                fill: pillColor,
              },
              valStr,
            ),
          );
        }
      }
    };

    if (t === "setup") {
      const initEdges = Array.from({ length: n - 1 }, (_, i) => ({ a: i, b: i + 1, odds: 0, passed: true }));
      drawFrontierArcs(initEdges, { setupMode: true });
    } else if (t === "build_point") {
      drawFrontierArcs(stepObj.tr.edges, { stopMode: false });

      // Directional pointer arrows trimmed neatly at node borders
      for (const ptr of stepObj.tr.pointers) {
        const x1 = posX[ptr.from];
        const y1 = posY[ptr.from];
        const x2 = posX[ptr.to];
        const y2 = posY[ptr.to];
        const dx = x2 - x1;
        const dy = y2 - y1;
        const dist = Math.hypot(dx, dy) || 1;
        const trimStart = ptr.from < n ? 14 : 22;
        const trimEnd = ptr.to < n ? 16 : 24;
        const sx = x1 + (dx / dist) * trimStart;
        const sy = y1 + (dy / dist) * trimStart;
        const ex = x2 - (dx / dist) * trimEnd;
        const ey = y2 - (dy / dist) * trimEnd;
        const mx = 0.5 * (sx + ex);
        const my = 0.5 * (sy + ey);
        const bow = ptr.from < ptr.to ? -14 : 14;
        const col = ptr.odds > 0 ? "#146b52" : "#c87a2b";
        const markerUrl = ptr.odds > 0 ? "url(#arrow-teal)" : "url(#arrow-amber)";
        frontierOverlay.appendChild(
          svgEl("path", {
            d: `M ${sx} ${sy} Q ${mx} ${my + bow} ${ex} ${ey}`,
            fill: "none",
            stroke: col,
            "stroke-width": 2.3,
            "marker-end": markerUrl,
          }),
        );
      }
    } else if (t === "build_stop") {
      drawFrontierArcs(stepObj.tr.edges, { stopMode: true });
    }

    svgNode.appendChild(frontierOverlay);

    // 3. Internal nodes up to visibleLimit (zero ghost future nodes!)
    const nodeGroup = svgEl("g");
    for (let nid = n; nid < visibleLimit; nid += 1) {
      let fill = "#eef3f1";
      let stroke = "#6a7e77";
      let strokeW = 1.4;
      let textWeight = 600;

      if (t === "build_point" || t === "build_stop") {
        if (activeSet.has(nid)) {
          fill = "#e4f2f6";
          stroke = "#15596e";
          strokeW = 2.1;
        }
      } else if (t === "build_contract" || t === "greedy_merge") {
        if (newParentSet.has(nid)) {
          fill = "#ddf2ec";
          stroke = "#0f766e";
          strokeW = 2.3;
          textWeight = 700;
        }
      } else if (t === "cut_dp") {
        const keepIt = cut.keep[nid] === 1;
        fill = keepIt ? "#e3f4ec" : "#fdf3e7";
        stroke = keepIt ? "#146b52" : "#c87a2b";
        strokeW = 1.9;
        textWeight = 700;
      } else if (t === "cut_final") {
        const isKept = cut.owner[nid] === nid;
        const underKept = cut.owner[nid] >= 0 && cut.owner[nid] !== nid;
        if (isKept) {
          fill = "#e3f4ec";
          stroke = "#146b52";
          strokeW = 2.2;
          textWeight = 700;
        } else if (underKept) {
          fill = "#f3f6f4";
          stroke = "#b8c7bf";
          strokeW = 1.2;
          textWeight = 500;
        } else {
          fill = "#fdf3e7";
          stroke = "#c87a2b";
          strokeW = 1.6;
        }
      }

      const spanCount = leafSpan[nid][1] - leafSpan[nid][0] + 1;
      const boxW = Math.max(40, Math.min(92, 26 + spanCount * 6));
      const boxH = 22;
      const g = svgEl("g");
      g.appendChild(
        svgEl("rect", {
          x: posX[nid] - boxW / 2,
          y: posY[nid] - boxH / 2,
          width: boxW,
          height: boxH,
          rx: 6,
          fill,
          stroke,
          "stroke-width": strokeW,
        }),
      );
      g.appendChild(
        svgEl(
          "text",
          {
            x: posX[nid],
            y: posY[nid] + 4,
            "text-anchor": "middle",
            "font-size": 10.5,
            "font-family": "JetBrains Mono, monospace",
            "font-weight": textWeight,
            fill: "#18231f",
          },
          nodeName(nid, leafSpan, preset),
        ),
      );

      // Show exact DP keep/open margin on every internal node during Bottom-Up DP
      if (t === "cut_dp") {
        const margin = cut.nodeWeight[nid] - cut.childSum[nid];
        const keepIt = cut.keep[nid] === 1;
        const badgeTxt = `${keepIt ? "✓" : "✕"} ${margin >= 0 ? "+" : "−"}${Math.abs(margin).toFixed(1)}`;
        g.appendChild(
          svgEl(
            "text",
            {
              x: posX[nid],
              y: posY[nid] - boxH / 2 - 5,
              "text-anchor": "middle",
              "font-size": 10,
              "font-weight": 700,
              "font-family": "STIX Two Text, Georgia, serif",
              fill: keepIt ? "#146b52" : "#b45d14",
            },
            badgeTxt,
          ),
        );
      }

      // Show odds badge on new binary greedy parent
      if (t === "greedy_merge" && newParentSet.has(nid)) {
        const odds = stepObj.tr.winner.odds;
        g.appendChild(
          svgEl(
            "text",
            {
              x: posX[nid],
              y: posY[nid] - boxH / 2 - 5,
              "text-anchor": "middle",
              "font-size": 10.5,
              "font-weight": 700,
              "font-family": "STIX Two Text, Georgia, serif",
              fill: "#0f766e",
            },
            `ρ = ${odds >= 0 ? "+" : "−"}${Math.abs(odds).toFixed(2)}`,
          ),
        );
      }

      nodeGroup.appendChild(g);
    }

    // 4. Leaves: neutral build colors until cut_final!
    for (let i = 0; i < n; i += 1) {
      const cid = cut.labels[i];
      let leafFill = "#33544b";
      let leafStroke = "#ffffff";
      let leafText = "#ffffff";
      if (t === "build_point" || t === "build_stop") {
        if (activeSet.has(i)) {
          leafFill = "#e4f2f6";
          leafStroke = "#15596e";
          leafText = "#18231f";
        }
      } else if (t === "cut_final") {
        leafFill = colorForCluster(cid);
      }

      nodeGroup.appendChild(
        svgEl("circle", {
          cx: posX[i],
          cy: leafY,
          r: 13.5,
          fill: leafFill,
          stroke: leafStroke,
          "stroke-width": activeSet.has(i) ? 2.2 : 2,
        }),
      );
      nodeGroup.appendChild(
        svgEl(
          "text",
          {
            x: posX[i],
            y: leafY + 4,
            "text-anchor": "middle",
            "font-size": 11,
            "font-weight": 700,
            "font-family": "JetBrains Mono, monospace",
            fill: leafText,
          },
          preset.labels[i],
        ),
      );
      nodeGroup.appendChild(
        svgEl(
          "text",
          {
            x: posX[i],
            y: leafY + 29,
            "text-anchor": "middle",
            "font-size": 11.5,
            "font-family": "STIX Two Text, Georgia, serif",
            fill: "#556660",
          },
          preset.values[i].toFixed(1),
        ),
      );
      if (t === "cut_final") {
        nodeGroup.appendChild(
          svgEl(
            "text",
            {
              x: posX[i],
              y: leafY + 47,
              "text-anchor": "middle",
              "font-size": 10.5,
              "font-weight": 600,
              "font-family": "JetBrains Mono, monospace",
              fill: leafFill,
            },
            `c${cid}`,
          ),
        );
      }
    }

    nodeGroup.appendChild(
      svgEl(
        "text",
        {
          x: 14,
          y: leafY + 29,
          "font-size": 12,
          "font-style": "italic",
          "font-family": "STIX Two Text, Georgia, serif",
          fill: "#7a8a83",
        },
        "x:",
      ),
    );
    if (t === "cut_final") {
      nodeGroup.appendChild(
        svgEl(
          "text",
          {
            x: 14,
            y: leafY + 47,
            "font-size": 11,
            "font-family": "Inter, sans-serif",
            fill: "#7a8a83",
          },
          "cut:",
        ),
      );
    }
    svgNode.appendChild(nodeGroup);
  }

  stepSlider.addEventListener("input", () => {
    stopPlay();
    state.step = Number(stepSlider.value);
    renderAll();
  });

  document.getElementById("c-prev").addEventListener("click", () => {
    stopPlay();
    state.step -= 1;
    renderAll();
  });

  document.getElementById("c-next").addEventListener("click", () => {
    stopPlay();
    state.step += 1;
    renderAll();
  });

  jumpBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      stopPlay();
      const target = btn.dataset.cJump;
      if (target === "setup") {
        state.step = 0;
      } else if (target === "build") {
        const idx = stepPlan.findIndex(
          (s) => s.type === "build_point" || s.type === "greedy_merge",
        );
        state.step = idx >= 0 ? idx : 0;
      } else if (target === "cut_dp") {
        const idx = stepPlan.findIndex((s) => s.type === "cut_dp");
        state.step = idx >= 0 ? idx : stepPlan.length - 1;
      } else {
        state.step = stepPlan.length - 1;
      }
      renderAll();
    });
  });

  playBtn.addEventListener("click", () => {
    if (state.timer !== null) {
      stopPlay();
      return;
    }
    const lastIdx = stepPlan.length - 1;
    if (state.step >= lastIdx) state.step = 0;
    playBtn.textContent = "Pause";
    renderAll();
    state.timer = setInterval(() => {
      if (state.step >= stepPlan.length - 1) {
        stopPlay();
        return;
      }
      state.step += 1;
      renderAll();
    }, 1050);
  });

  alphaSlider.addEventListener("input", () => {
    state.logAlpha = Number(alphaSlider.value);
    treeDirty = true;
    jumpTargetOnBuild = "keep";
    renderAll();
  });

  threshSlider.addEventListener("input", () => {
    state.threshold = Number(threshSlider.value);
    treeDirty = true;
    jumpTargetOnBuild = "build_first";
    renderAll();
  });

  varSlider.addEventListener("input", () => {
    state.log10Var = Number(varSlider.value);
    treeDirty = true;
    alphaRangeDirty = true;
    jumpTargetOnBuild = "keep";
    renderAll();
  });

  pvarSlider.addEventListener("input", () => {
    state.log10PriorVar = Number(pvarSlider.value);
    treeDirty = true;
    alphaRangeDirty = true;
    jumpTargetOnBuild = "keep";
    renderAll();
  });

  mu0Slider.addEventListener("input", () => {
    state.priorMean = Number(mu0Slider.value);
    treeDirty = true;
    alphaRangeDirty = true;
    jumpTargetOnBuild = "keep";
    renderAll();
  });

  renderAll();
}

function extractAchievablePlateaus(tree, path, maxButtons = 7) {
  const groups = [];
  for (const pt of path) {
    const last = groups[groups.length - 1];
    if (last && last.k === pt.nClusters) {
      last.maxLa = pt.logAlpha;
    } else {
      groups.push({ k: pt.nClusters, minLa: pt.logAlpha, maxLa: pt.logAlpha });
    }
  }

  for (const g of groups) {
    g.width = g.maxLa - g.minLa;
    const mid = 0.5 * (g.minLa + g.maxLa);
    const c1 = Number(mid.toFixed(1));
    const c2 = Number(mid.toFixed(2));
    if (bestCutLogAlpha(tree, c1, false).nClusters === g.k) {
      g.logAlpha = c1;
    } else if (bestCutLogAlpha(tree, c2, false).nClusters === g.k) {
      g.logAlpha = c2;
    } else {
      g.logAlpha = mid;
    }
  }

  if (groups.length <= maxButtons) {
    return groups;
  }

  const chosen = new Map();
  chosen.set(groups[0].k, groups[0]);
  chosen.set(groups[groups.length - 1].k, groups[groups.length - 1]);

  let defaultGroup = groups[0];
  let bestZeroDist = Infinity;
  for (const g of groups) {
    const dist = 0 >= g.minLa && 0 <= g.maxLa ? 0 : Math.min(Math.abs(g.minLa), Math.abs(g.maxLa));
    if (dist < bestZeroDist) {
      bestZeroDist = dist;
      defaultGroup = g;
    }
  }
  chosen.set(defaultGroup.k, defaultGroup);

  const rest = groups
    .filter((g) => !chosen.has(g.k))
    .sort((a, b) => b.width - a.width || a.k - b.k);
  for (const g of rest) {
    if (chosen.size >= maxButtons) break;
    chosen.set(g.k, g);
  }

  return Array.from(chosen.values()).sort((a, b) => a.k - b.k);
}

// =========================================================================
// Section 3: Multi-Scale Tabular k-NN Cut Playground (All Hyperparameters)
// =========================================================================
function initTabular(data) {
  const tab = data.tabular;
  const nSamples = tab.points.length;
  const defaultK = tab.k || 12;
  const stdPrep = safeStandardize(tab.points);
  const rawPrep = flattenPoints(tab.points);
  const defaultEdges = {
    u: Uint32Array.from(tab.edges.u),
    v: Uint32Array.from(tab.edges.v),
  };

  const DEFAULTS = {
    modelKey: "nig",
    mode: tab.default_mode || "rosecut",
    logAlpha: 0,
    threshold: tab.default_threshold ?? 0.5,
    knnK: defaultK,
    log10Kappa0: -2.0, // 0.01
    log10A0: 0.0, // 1.0
    log10B0: Math.log10(0.25), // empirical default = 0.25 at var(X)=1, a0=1
    log10Var: Math.log10(tab.gaussian_defaults?.variance ?? 0.08),
    log10PriorVar: Math.log10(tab.gaussian_defaults?.prior_variance ?? 15.0),
    priorMean: 0,
  };

  const state = { ...DEFAULTS };

  const modelPills = document.getElementById("t-model-pills");
  const modePills = document.getElementById("t-mode-pills");
  const kButtons = document.getElementById("t-k-buttons");
  const resetBtn = document.getElementById("t-reset");
  const tBadge = document.getElementById("t-badge");
  const tTitle = document.getElementById("t-title");
  const tDesc = document.getElementById("t-desc");
  const alphaSlider = document.getElementById("t-alpha-slider");
  const alphaVal = document.getElementById("t-alpha-val");
  const threshCard = document.getElementById("t-thresh-card");
  const threshSlider = document.getElementById("t-thresh-slider");
  const threshVal = document.getElementById("t-thresh-val");
  const threshHelp = document.getElementById("t-thresh-help");
  const knnSlider = document.getElementById("t-k-slider");
  const knnVal = document.getElementById("t-k-val");
  const mu0Slider = document.getElementById("t-mu0-slider");
  const mu0Val = document.getElementById("t-mu0-val");
  const kappaCard = document.getElementById("t-kappa-card");
  const kappaSlider = document.getElementById("t-kappa-slider");
  const kappaVal = document.getElementById("t-kappa-val");
  const kappaHelp = document.getElementById("t-kappa-help");
  const a0Card = document.getElementById("t-a0-card");
  const a0Slider = document.getElementById("t-a0-slider");
  const a0Val = document.getElementById("t-a0-val");
  const a0Help = document.getElementById("t-a0-help");
  const b0Card = document.getElementById("t-b0-card");
  const b0Slider = document.getElementById("t-b0-slider");
  const b0Val = document.getElementById("t-b0-val");
  const b0Help = document.getElementById("t-b0-help");
  const varCard = document.getElementById("t-var-card");
  const varSlider = document.getElementById("t-var-slider");
  const varVal = document.getElementById("t-var-val");
  const varHelp = document.getElementById("t-var-help");
  const pvarCard = document.getElementById("t-pvar-card");
  const pvarSlider = document.getElementById("t-pvar-slider");
  const pvarVal = document.getElementById("t-pvar-val");
  const pvarHelp = document.getElementById("t-pvar-help");
  const scatterSvg = document.getElementById("t-scatter-svg");
  const pathSvg = document.getElementById("t-path-svg");
  const metrics = document.getElementById("t-metrics");

  let activeEdges = defaultEdges;
  let activeTree = null;
  let activePath = null;
  let edgesDirty = false;
  let treeDirty = true;

  for (const [key, title] of [
    ["nig", "NIG (Heteroscedastic)"],
    ["gaussian", "Gaussian (Isotropic)"],
  ]) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill";
    btn.dataset.modelKey = key;
    btn.textContent = title;
    btn.addEventListener("click", () => {
      state.modelKey = key;
      treeDirty = true;
      configureModelSliders();
      rebuildTree();
      render();
    });
    modelPills.appendChild(btn);
  }

  const TAB_MODE_LABELS = {
    rosecut: "RoseCut",
    global_greedy: "Global Greedy",
  };
  for (const m of ["rosecut", "global_greedy"]) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill";
    btn.dataset.modeKey = m;
    btn.textContent = TAB_MODE_LABELS[m];
    btn.addEventListener("click", () => {
      state.mode = m;
      treeDirty = true;
      rebuildTree();
      render();
    });
    modePills.appendChild(btn);
  }

  function renderKButtons() {
    kButtons.innerHTML = "";
    const plateaus = extractAchievablePlateaus(activeTree, activePath, 7);
    for (const p of plateaus) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-sm";
      btn.dataset.targetK = String(p.k);
      btn.textContent = String(p.k);
      btn.addEventListener("click", () => {
        state.logAlpha = p.logAlpha;
        render();
      });
      kButtons.appendChild(btn);
    }
  }

  function configureModelSliders() {
    const isNig = state.modelKey === "nig";

    kappaCard.classList.toggle("is-disabled", !isNig);
    kappaSlider.disabled = !isNig;
    a0Card.classList.toggle("is-disabled", !isNig);
    a0Slider.disabled = !isNig;
    b0Card.classList.toggle("is-disabled", !isNig);
    b0Slider.disabled = !isNig;

    varCard.classList.toggle("is-disabled", isNig);
    varSlider.disabled = isNig;
    pvarCard.classList.toggle("is-disabled", isNig);
    pvarSlider.disabled = isNig;

    if (isNig) {
      kappaHelp.textContent = "Mean shrinkage weight (NIG prior).";
      a0Help.textContent = "Inv-Gamma shape strength on variances.";
      b0Help.textContent = "Inv-Gamma scale setting cluster variance.";
      varHelp.textContent = "Gaussian only (NIG infers variance).";
      pvarHelp.innerHTML = 'Gaussian only (NIG uses <span class="math" data-tex="\\kappa_0"><i>κ</i><sub>0</sub></span>).';
      renderMath(pvarHelp);

      mu0Slider.min = "-3.0";
      mu0Slider.max = "3.0";
      mu0Slider.step = "0.1";
    } else {
      kappaHelp.innerHTML = 'NIG only (Gaussian uses <span class="math" data-tex="\\tau^2"><i>τ</i><sup>2</sup></span>).';
      renderMath(kappaHelp);
      a0Help.innerHTML = 'NIG only (fixed <span class="math" data-tex="\\sigma^2"><i>σ</i><sup>2</sup></span> in Gaussian).';
      renderMath(a0Help);
      b0Help.innerHTML = 'NIG only (fixed <span class="math" data-tex="\\sigma^2"><i>σ</i><sup>2</sup></span> in Gaussian).';
      renderMath(b0Help);
      varHelp.textContent = "Shared isotropic observation noise.";
      pvarHelp.textContent = "Prior spread of cluster means.";

      mu0Slider.min = "-4.0";
      mu0Slider.max = "4.0";
      mu0Slider.step = "0.2";
    }
    state.priorMean = Math.max(
      Number(mu0Slider.min),
      Math.min(Number(mu0Slider.max), state.priorMean),
    );
  }

  function rebuildTree() {
    if (edgesDirty) {
      activeEdges = state.knnK === defaultK ? defaultEdges : buildKnnGraphJs(tab.points, state.knnK);
      edgesDirty = false;
    }
    const isNig = state.modelKey === "nig";
    const prep = isNig ? stdPrep : rawPrep;
    const model = isNig
      ? makeNigModel(
          2,
          prep.data,
          nSamples,
          10 ** state.log10Kappa0,
          10 ** state.log10A0,
          10 ** state.log10B0,
          state.priorMean,
        )
      : makeGaussianModel(
          2,
          10 ** state.log10Var,
          10 ** state.log10PriorVar,
          state.priorMean,
        );

    activeTree = fitGraphJs(nSamples, prep.data, activeEdges.u, activeEdges.v, model, {
      alpha: 1.0,
      mode: state.mode,
      threshold: state.threshold,
    });
    activePath = cutPath(activeTree, 96, 0.25);
    treeDirty = false;

    const lo = activePath[0].logAlpha;
    const hi = activePath[activePath.length - 1].logAlpha;
    alphaSlider.min = String(lo);
    alphaSlider.max = String(hi);
    alphaSlider.step = hi - lo > 400 ? "1" : "0.5";
    state.logAlpha = Math.max(lo, Math.min(hi, state.logAlpha));
    renderKButtons();
  }

  function render() {
    if (treeDirty || edgesDirty || !activeTree) rebuildTree();

    modelPills.querySelectorAll(".pill").forEach((el) => {
      el.classList.toggle("active", el.dataset.modelKey === state.modelKey);
    });
    modePills.querySelectorAll(".pill").forEach((el) => {
      el.classList.toggle("active", el.dataset.modeKey === state.mode);
    });

    alphaSlider.value = String(state.logAlpha);
    alphaVal.textContent = state.logAlpha.toFixed(1);

    threshCard.classList.remove("is-disabled");
    threshSlider.disabled = false;
    threshSlider.value = String(state.threshold);
    threshVal.textContent = state.threshold.toFixed(2);
    if (state.mode === "rosecut") {
      if (state.threshold <= 0) {
        threshHelp.innerHTML =
          'Unconditional (<span class="math" data-tex="t = 0"><i>t</i> = 0</span>): <span class="math" data-tex="\\le \\lceil \\log_2 N \\rceil">≤ ⌈log<sub>2</sub> <i>N</i>⌉</span> rounds.';
      } else {
        threshHelp.innerHTML =
          'Warm-start <span class="math" data-tex="r > t"><i>r</i> &gt; <i>t</i></span>, then finishes to 1 root.';
      }
    } else {
      threshHelp.innerHTML =
        'Stops when max edge <span class="math" data-tex="r \\le t"><i>r</i> ≤ <i>t</i></span> (<span class="mono">0</span> = full tree).';
    }
    renderMath(threshHelp);

    knnSlider.value = String(state.knnK);
    knnVal.textContent = String(state.knnK);

    mu0Slider.value = String(state.priorMean);
    mu0Val.textContent = state.priorMean.toFixed(1);

    kappaSlider.value = String(state.log10Kappa0);
    kappaVal.textContent = fmtNum(10 ** state.log10Kappa0);

    a0Slider.value = String(state.log10A0);
    a0Val.textContent = fmtNum(10 ** state.log10A0);

    b0Slider.value = String(state.log10B0);
    b0Val.textContent = fmtNum(10 ** state.log10B0);

    varSlider.value = String(state.log10Var);
    varVal.textContent = fmtNum(10 ** state.log10Var);

    pvarSlider.value = String(state.log10PriorVar);
    pvarVal.textContent = fmtNum(10 ** state.log10PriorVar);

    const cut = bestCutLogAlpha(activeTree, state.logAlpha, true);
    const ari = adjustedRandIndex(tab.truth, cut.labels);

    kButtons.querySelectorAll("button").forEach((btn) => {
      btn.classList.toggle("btn-primary", Number(btn.dataset.targetK) === cut.nClusters);
    });

    drawTabularScatter(scatterSvg, tab.points, activeEdges, cut.labels);
    drawCutPathChart(pathSvg, activePath, state.logAlpha, cut, {
      height: 400,
      onSelectLogAlpha: (la) => {
        state.logAlpha = la;
        render();
      },
    });

    const name = state.modelKey === "nig" ? "NIG" : "Gaussian";
    tBadge.textContent = `${name} · ${TAB_MODE_LABELS[state.mode] || state.mode}`;
    if (state.modelKey === "nig" && ari >= 0.98) {
      tBadge.className = "phase-badge cut";
      tTitle.textContent = `${name} Cut at log α = ${state.logAlpha.toFixed(1)} → ${cut.nClusters} Cluster${cut.nClusters === 1 ? "" : "s"} · Recovers All 4 Spreads (ARI = ${ari.toFixed(3)})`;
      tDesc.innerHTML =
        'Unlike isotropic Gaussian, <strong>NIG</strong> infers each cluster’s own variance — keeping both the tight (<span class="math" data-tex="\\sigma = 0.14"><i>σ</i> = 0.14</span>) and wide (<span class="math" data-tex="\\sigma = 1.05"><i>σ</i> = 1.05</span>) clouds intact. Click <strong>Gaussian</strong> or drag <span class="math" data-tex="\\log \\alpha">log <i>α</i></span> to compare.';
    } else if (state.modelKey === "gaussian" && cut.nClusters >= 7 && ari < 0.9) {
      const curVar = 10 ** state.log10Var;
      tBadge.className = "phase-badge cut-dp";
      tTitle.textContent = `Gaussian Cut at log α = ${state.logAlpha.toFixed(1)} → ${cut.nClusters} Clusters · Shatters Diffuse Cloud (ARI = ${ari.toFixed(3)})`;
      tDesc.innerHTML =
        `With fixed <span class="math" data-tex="\\sigma^2 = ${fmtNum(curVar)}"><i>σ</i><sup>2</sup> = ${fmtNum(curVar)}</span>, Gaussian fits tight groups well but breaks up the diffuse <span class="math" data-tex="\\sigma = 1.05"><i>σ</i> = 1.05</span> cloud. Raise <span class="math" data-tex="\\sigma^2"><i>σ</i><sup>2</sup></span> toward 1.5 to see tight clusters merge instead.`;
    } else {
      tBadge.className = `phase-badge ${state.modelKey === "nig" ? "build" : "cut-dp"}`;
      tTitle.textContent = `${name} Cut at log α = ${state.logAlpha.toFixed(1)} → ${cut.nClusters} Cluster${cut.nClusters === 1 ? "" : "s"}`;
      tDesc.innerHTML =
        'Drag <span class="math" data-tex="\\log \\alpha">log <i>α</i></span>, click anywhere along the <strong>Cut Path</strong> curve, or choose an achievable cluster count above to explore coarsening and splitting in <span class="math" data-tex="\\mathcal{O}(N)">O(<i>N</i>)</span> time.';
    }
    renderMath(tDesc);

    makeChips(metrics, [
      { label: "Clusters", value: String(cut.nClusters), highlight: true },
      { label: "ARI vs. 4 Truth", value: ari.toFixed(3), highlight: ari > 0.95 },
      { label: "Roots", value: String(activeTree.nRoots) },
      { label: "Rounds", value: String(activeTree.nRounds) },
      { label: "Edges Scored", value: activeTree.edgesScored.toLocaleString() },
      { label: "Log Score", value: cut.logScore.toFixed(1) },
    ]);
  }

  function drawTabularScatter(svgNode, points, edges, labels) {
    svgNode.innerHTML = "";
    const W = 560;
    const H = 400;
    const pad = 32;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const [px, py] of points) {
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
    const sx = (x) => pad + ((x - minX) / Math.max(1e-6, maxX - minX)) * (W - 2 * pad);
    const sy = (y) => H - pad - ((y - minY) / Math.max(1e-6, maxY - minY)) * (H - 2 * pad);

    const eg = svgEl("g", { stroke: "#8ea098", "stroke-width": 0.85, opacity: 0.35 });
    for (let e = 0; e < edges.u.length; e += 1) {
      const a = points[edges.u[e]];
      const b = points[edges.v[e]];
      eg.appendChild(
        svgEl("line", {
          x1: sx(a[0]).toFixed(1),
          y1: sy(a[1]).toFixed(1),
          x2: sx(b[0]).toFixed(1),
          y2: sy(b[1]).toFixed(1),
        }),
      );
    }
    svgNode.appendChild(eg);

    const pg = svgEl("g");
    for (let i = 0; i < points.length; i += 1) {
      pg.appendChild(
        svgEl("circle", {
          cx: sx(points[i][0]).toFixed(1),
          cy: sy(points[i][1]).toFixed(1),
          r: 4.3,
          fill: colorForCluster(labels[i]),
          stroke: "#ffffff",
          "stroke-width": 1.0,
        }),
      );
    }
    svgNode.appendChild(pg);

    // Subtle cluster spread callouts anchored cleanly with soft halo backing
    const callouts = [
      [-3.6, -2.35, "Tight (σ = 0.14)", 96],
      [-2.6, 2.75, "Medium (σ = 0.36)", 108],
      [3.1, -3.75, "Wide (σ = 1.05)", 96],
      [3.4, 3.3, "Medium (σ = 0.36)", 108],
    ];
    for (const [cx, cy, label, pillW] of callouts) {
      const xPos = Math.max(60, Math.min(W - 60, sx(cx)));
      const yPos = Math.max(18, Math.min(H - 10, sy(cy)));
      svgNode.appendChild(
        svgEl("rect", {
          x: (xPos - pillW / 2).toFixed(1),
          y: (yPos - 11.5).toFixed(1),
          width: pillW,
          height: 15,
          rx: 7,
          fill: "rgba(245, 247, 245, 0.88)",
        }),
      );
      svgNode.appendChild(
        svgEl(
          "text",
          {
            x: xPos.toFixed(1),
            y: yPos.toFixed(1),
            "text-anchor": "middle",
            "font-size": 11.5,
            "font-style": "italic",
            "font-family": "STIX Two Text, Georgia, serif",
            fill: "#3d4f48",
          },
          label,
        ),
      );
    }
  }

  alphaSlider.addEventListener("input", () => {
    state.logAlpha = Number(alphaSlider.value);
    render();
  });

  threshSlider.addEventListener("input", () => {
    state.threshold = Number(threshSlider.value);
    treeDirty = true;
    render();
  });

  knnSlider.addEventListener("input", () => {
    state.knnK = Number(knnSlider.value);
    edgesDirty = true;
    treeDirty = true;
    render();
  });

  kappaSlider.addEventListener("input", () => {
    state.log10Kappa0 = Number(kappaSlider.value);
    treeDirty = true;
    render();
  });

  a0Slider.addEventListener("input", () => {
    state.log10A0 = Number(a0Slider.value);
    treeDirty = true;
    render();
  });

  b0Slider.addEventListener("input", () => {
    state.log10B0 = Number(b0Slider.value);
    treeDirty = true;
    render();
  });

  varSlider.addEventListener("input", () => {
    state.log10Var = Number(varSlider.value);
    treeDirty = true;
    render();
  });

  pvarSlider.addEventListener("input", () => {
    state.log10PriorVar = Number(pvarSlider.value);
    treeDirty = true;
    render();
  });

  mu0Slider.addEventListener("input", () => {
    state.priorMean = Number(mu0Slider.value);
    treeDirty = true;
    render();
  });

  resetBtn.addEventListener("click", () => {
    Object.assign(state, DEFAULTS);
    activeEdges = defaultEdges;
    edgesDirty = false;
    treeDirty = true;
    configureModelSliders();
    rebuildTree();
    render();
  });

  configureModelSliders();
  rebuildTree();
  render();
}

function drawCutPathChart(
  svgNode,
  path,
  curLogAlpha,
  curCut,
  { height = 400, onSelectLogAlpha = null } = {},
) {
  svgNode.innerHTML = "";
  const W = 430;
  const H = height;
  const padL = 52;
  const padR = 18;
  const padT = 34;
  const padB = 42;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const mathFont = "STIX Two Text, Georgia, serif";

  const minLa = path[0].logAlpha;
  const maxLa = path[path.length - 1].logAlpha;
  const maxK = Math.max(2, path[path.length - 1].nClusters);
  const logMaxK = Math.log2(maxK);

  const sx = (la) => padL + ((la - minLa) / Math.max(1e-6, maxLa - minLa)) * plotW;
  const sy = (k) => {
    const frac = Math.log2(Math.max(1, k)) / Math.max(1e-6, logMaxK);
    return H - padB - frac * plotH;
  };

  // Header & interactive hint
  svgNode.appendChild(
    svgEl(
      "text",
      {
        x: padL,
        y: 18,
        "font-size": 12.5,
        "font-weight": 700,
        "font-family": "Inter, sans-serif",
        fill: "#18231f",
      },
      "Cut Path: Clusters K vs. log α",
    ),
  );
  if (onSelectLogAlpha) {
    svgNode.appendChild(
      svgEl(
        "text",
        {
          x: W - padR,
          y: 18,
          "text-anchor": "end",
          "font-size": 10.5,
          "font-family": "Inter, sans-serif",
          fill: "#7a8a83",
        },
        "Click chart to jump",
      ),
    );
  }

  // Log-scale horizontal gridlines & power-of-2 ticks
  const candidates =
    maxK > 500 || H < 300
      ? [1, 4, 16, 64, 256, 1024, 4096, 16384]
      : [1, 2, 4, 8, 16, 32, 64, 128, 256];
  const yTop = sy(maxK);
  const yBot = sy(1);
  const ticks = [1];
  for (const cand of candidates) {
    if (cand <= 1 || cand >= maxK) continue;
    const yc = sy(cand);
    if (yc - yTop >= 14 && yBot - yc >= 12) {
      ticks.push(cand);
    }
  }
  ticks.push(maxK);

  for (const tk of ticks) {
    const yy = sy(tk);
    svgNode.appendChild(
      svgEl("line", {
        x1: padL,
        y1: yy.toFixed(1),
        x2: W - padR,
        y2: yy.toFixed(1),
        stroke: tk === 1 ? "#b7c4bd" : "#e3e9e6",
        "stroke-dasharray": tk === 1 ? "none" : "3,3",
      }),
    );
    svgNode.appendChild(
      svgEl(
        "text",
        {
          x: padL - 7,
          y: (yy + 4).toFixed(1),
          "text-anchor": "end",
          "font-size": 11,
          "font-family": mathFont,
          fill: "#556660",
        },
        tk.toLocaleString(),
      ),
    );
  }

  svgNode.appendChild(
    svgEl("line", { x1: padL, y1: padT, x2: padL, y2: H - padB, stroke: "#b7c4bd" }),
  );

  // Numeric x-axis bounds + 0 marker when visually clear of both endpoints
  const xTicks = [minLa];
  const x0 = sx(0);
  if (x0 - sx(minLa) >= 34 && sx(maxLa) - x0 >= 34) xTicks.push(0);
  xTicks.push(maxLa);
  for (const xt of xTicks) {
    const xx = sx(xt);
    svgNode.appendChild(
      svgEl("line", {
        x1: xx.toFixed(1),
        y1: H - padB,
        x2: xx.toFixed(1),
        y2: H - padB + 4,
        stroke: "#98a8a1",
      }),
    );
    svgNode.appendChild(
      svgEl(
        "text",
        {
          x: xx.toFixed(1),
          y: H - padB + 16,
          "text-anchor": xt === minLa ? "start" : xt === maxLa ? "end" : "middle",
          "font-size": 10.5,
          "font-family": mathFont,
          fill: "#6a7b74",
        },
        xt === 0 ? "0" : xt.toFixed(0),
      ),
    );
  }

  const xLabel = svgEl(
    "text",
    {
      x: (padL + W - padR) / 2,
      y: H - 6,
      "text-anchor": "middle",
      "font-size": 12.5,
      "font-family": mathFont,
      fill: "#556660",
    },
    "log ",
  );
  xLabel.appendChild(svgEl("tspan", { "font-style": "italic" }, "α"));
  svgNode.appendChild(xLabel);

  // Shaded area + monotonic step curve path
  let d = "";
  for (let i = 0; i < path.length; i += 1) {
    const x = sx(path[i].logAlpha).toFixed(1);
    const y = sy(path[i].nClusters).toFixed(1);
    if (i === 0) {
      d += `M ${x} ${y} `;
    } else if (path[i].nClusters === path[i - 1].nClusters) {
      d += `L ${x} ${y} `;
    } else {
      const prevY = sy(path[i - 1].nClusters).toFixed(1);
      d += `L ${x} ${prevY} L ${x} ${y} `;
    }
  }
  const areaD = `${d} L ${sx(maxLa).toFixed(1)} ${H - padB} L ${sx(minLa).toFixed(1)} ${H - padB} Z`;
  svgNode.appendChild(svgEl("path", { d: areaD, fill: "rgba(20, 107, 82, 0.08)" }));
  svgNode.appendChild(
    svgEl("path", { d, fill: "none", stroke: "#146b52", "stroke-width": 2.4 }),
  );

  // Current cursor
  const clampedX = Math.max(padL, Math.min(W - padR, sx(curLogAlpha)));
  const clampedY = Math.max(padT, Math.min(H - padB, sy(curCut.nClusters)));
  svgNode.appendChild(
    svgEl("line", {
      x1: clampedX,
      y1: padT,
      x2: clampedX,
      y2: H - padB,
      stroke: "#c87a2b",
      "stroke-width": 1.6,
      "stroke-dasharray": "4,3",
    }),
  );
  svgNode.appendChild(
    svgEl("circle", {
      cx: clampedX,
      cy: clampedY,
      r: 5.5,
      fill: "#c87a2b",
      stroke: "#ffffff",
      "stroke-width": 1.8,
    }),
  );

  const badgeRight = clampedX > W - padR - 72;
  const badgeY = clampedY < padT + 20 ? clampedY + 18 : Math.min(H - padB - 6, clampedY - 8);
  const kBadge = svgEl("text", {
    x: badgeRight ? clampedX - 8 : clampedX + 8,
    y: badgeY,
    "text-anchor": badgeRight ? "end" : "start",
    "font-size": 13,
    "font-weight": 700,
    "font-family": mathFont,
    fill: "#18231f",
  });
  kBadge.appendChild(svgEl("tspan", { "font-style": "italic" }, "K"));
  kBadge.appendChild(document.createTextNode(` = ${curCut.nClusters}`));
  svgNode.appendChild(kBadge);

  if (onSelectLogAlpha) {
    const hitRect = svgEl("rect", {
      x: padL,
      y: padT,
      width: plotW,
      height: plotH,
      fill: "transparent",
      style: "cursor: crosshair",
    });
    hitRect.addEventListener("click", (evt) => {
      const rect = svgNode.getBoundingClientRect();
      if (!rect.width) return;
      const svgX = ((evt.clientX - rect.left) / rect.width) * W;
      const ratio = Math.max(0, Math.min(1, (svgX - padL) / plotW));
      const la = minLa + ratio * (maxLa - minLa);
      onSelectLogAlpha(Number(la.toFixed(1)));
    });
    svgNode.appendChild(hitRect);
  }
}

// =========================================================================
// Section 4: 2D Spatial Maps (Synthetic Masked + Denmark 128x128)
// =========================================================================
function initSpatialMaps(examplesData) {
  const datasets = {
    synthetic: prepareSyntheticDataset(examplesData.spatial_synthetic),
    denmark: null,
  };

  const state = {
    datasetKey: "synthetic",
    mode: "rosecut",
    viewMode: "overlay",
    logAlpha: 0,
  };
  const MAP_MODE_LABELS = {
    rosecut: "RoseCut (t = 0)",
    rosecut_t05: "RoseCut (t = 0.5)",
    global_greedy: "Global Greedy",
  };

  const datasetPills = document.getElementById("m-dataset-pills");
  const modePills = document.getElementById("m-mode-pills");
  const viewPills = document.getElementById("m-view-pills");
  const alphaSlider = document.getElementById("m-alpha-slider");
  const alphaVal = document.getElementById("m-alpha-val");
  const kButtons = document.getElementById("m-k-buttons");
  const resetBtn = document.getElementById("m-reset-alpha");
  const canvas = document.getElementById("spatial-canvas");
  const offscreen = document.createElement("canvas");
  const offCtx = offscreen.getContext("2d");
  const pathSvg = document.getElementById("m-path-svg");
  const note = document.getElementById("m-note");
  const metrics = document.getElementById("m-metrics");

  function prepareSyntheticDataset(raw) {
    const [h, w] = raw.shape;
    const rgb = decodeUint8Base64(raw.rgb_b64);
    const mask = decodeUint8Base64(raw.mask_b64);
    const indexMap = decodeInt32Base64(raw.index_map_b64);
    const trees = {};
    const paths = {};
    for (const [m, tRaw] of Object.entries(raw.modes)) {
      trees[m] = hydrateHierarchy(tRaw);
      paths[m] = cutPath(trees[m], 64, 0.25);
    }
    return {
      title: "Synthetic Masked Terrain (64×64)",
      h,
      w,
      nValid: raw.n_valid,
      nMasked: raw.n_masked,
      rgb,
      mask,
      indexMap,
      fieldId: null,
      trees,
      paths,
      kPresets: [3, 5, 12, 30],
      description:
        "fit_grid with 8-connectivity and a boolean mask (irregular central lake + corners). " +
        "Masked pixels always receive label -1.",
    };
  }

  function prepareDenmarkDataset(raw) {
    const [h, w] = raw.shape;
    const rgb = decodeUint8Base64(raw.rgb_b64);
    const fieldId = decodeUint16Base64(raw.field_id_b64);
    const trees = {};
    const paths = {};
    for (const [m, tRaw] of Object.entries(raw.modes)) {
      trees[m] = hydrateHierarchy(tRaw);
      paths[m] = cutPath(trees[m], 64, 0.25);
    }
    return {
      title: "Denmark AlphaEarth Crop (128×128×64)",
      h,
      w,
      nValid: h * w,
      nMasked: 0,
      rgb,
      mask: null,
      indexMap: null,
      fieldId,
      trees,
      paths,
      kPresets: [40, 120, 235, 500],
      description:
        "Real 128×128×64 AlphaEarth crop from Jutland (PCA false-color RGB base). " +
        "RoseCut (t = 0) recovers 235 parcels (81.46% purity) at α = 1 while Global Greedy stops at 61.",
    };
  }

  function renderControls() {
    datasetPills.querySelectorAll(".pill").forEach((el) => el.remove());
    const dsEntries = [
      ["synthetic", "Synthetic Masked (64×64)"],
      ["denmark", datasets.denmark ? "Denmark Satellite (128×128)" : "Denmark (Loading…)"],
    ];
    for (const [key, label] of dsEntries) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pill${state.datasetKey === key ? " active" : ""}`;
      btn.textContent = label;
      btn.disabled = key === "denmark" && !datasets.denmark;
      btn.addEventListener("click", () => {
        state.datasetKey = key;
        const ds = datasets[key];
        if (!ds.trees[state.mode]) {
          state.mode = Object.keys(ds.trees)[0];
        }
        state.logAlpha = 0;
        syncRange();
        renderAll();
      });
      datasetPills.appendChild(btn);
    }

    const ds = datasets[state.datasetKey];
    modePills.querySelectorAll(".pill").forEach((el) => el.remove());
    for (const m of Object.keys(ds.trees)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pill${m === "rosecut_t05" ? " amber" : ""}${state.mode === m ? " active" : ""}`;
      btn.textContent = MAP_MODE_LABELS[m] || m;
      btn.addEventListener("click", () => {
        state.mode = m;
        syncRange();
        renderAll();
      });
      modePills.appendChild(btn);
    }

    viewPills.querySelectorAll(".pill").forEach((el) => el.remove());
    for (const [vKey, vLabel] of [
      ["overlay", "RGB + Borders"],
      ["regions", "Regions"],
      ["rgb", "Base RGB"],
    ]) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pill${state.viewMode === vKey ? " active" : ""}`;
      btn.textContent = vLabel;
      btn.addEventListener("click", () => {
        state.viewMode = vKey;
        renderAll();
      });
      viewPills.appendChild(btn);
    }

    kButtons.innerHTML = "";
    for (const k of ds.kPresets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-sm";
      btn.textContent = `k=${k}`;
      btn.addEventListener("click", () => {
        const tree = ds.trees[state.mode];
        const path = ds.paths[state.mode];
        const lo = path[0].logAlpha;
        const hi = path[path.length - 1].logAlpha;
        const tightLo = Number.isFinite(path.tightLo) ? path.tightLo : (path[1]?.logAlpha ?? lo);
        const tightHi = Number.isFinite(path.tightHi)
          ? path.tightHi
          : (path[path.length - 2]?.logAlpha ?? hi);
        let nextLa;
        if (k <= tree.nRoots) {
          nextLa = Number((0.5 * (lo + tightLo)).toFixed(1));
        } else if (k >= tree.nLeaves) {
          nextLa = Number((0.5 * (tightHi + hi)).toFixed(1));
        } else {
          const cut = cutK(tree, k);
          nextLa = Math.max(lo, Math.min(hi, Number(cut.logAlpha.toFixed(1))));
        }
        state.logAlpha = Number.isFinite(nextLa) ? nextLa : lo;
        renderAll();
      });
      kButtons.appendChild(btn);
    }
  }

  function syncRange() {
    const ds = datasets[state.datasetKey];
    const path = ds.paths[state.mode];
    const lo = path[0].logAlpha;
    const hi = path[path.length - 1].logAlpha;
    alphaSlider.min = String(lo);
    alphaSlider.max = String(hi);
    alphaSlider.step = hi - lo > 1000 ? "2" : hi - lo > 300 ? "1" : "0.5";
    state.logAlpha = Math.max(lo, Math.min(hi, state.logAlpha));
  }

  function renderCanvas(ds, cut) {
    const { h, w, rgb, mask, indexMap } = ds;
    const scale = Math.max(4, Math.round(512 / Math.max(w, h)));
    if (offscreen.width !== w || offscreen.height !== h) {
      offscreen.width = w;
      offscreen.height = h;
    }
    if (canvas.width !== w * scale || canvas.height !== h * scale) {
      canvas.width = w * scale;
      canvas.height = h * scale;
    }

    const imgData = offCtx.createImageData(w, h);
    const out = imgData.data;
    const pixelLabels = new Int32Array(h * w);
    for (let i = 0; i < h * w; i += 1) {
      if (mask && !mask[i]) {
        pixelLabels[i] = -1;
        const p = i * 4;
        out[p] = 226;
        out[p + 1] = 233;
        out[p + 2] = 230;
        out[p + 3] = 255;
      } else {
        const nodeIdx = indexMap ? indexMap[i] : i;
        const lab = cut.labels[nodeIdx];
        pixelLabels[i] = lab;
        const p = i * 4;
        if (state.viewMode === "regions") {
          const [cr, cg, cb] = rgbForCluster(lab);
          out[p] = cr;
          out[p + 1] = cg;
          out[p + 2] = cb;
        } else {
          out[p] = rgb[i * 3];
          out[p + 1] = rgb[i * 3 + 1];
          out[p + 2] = rgb[i * 3 + 2];
        }
        out[p + 3] = 255;
      }
    }
    offCtx.putImageData(imgData, 0, 0);

    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);

    if (state.viewMode !== "rgb") {
      ctx.beginPath();
      for (let y = 0; y < h; y += 1) {
        const rowOff = y * w;
        for (let x = 0; x < w; x += 1) {
          const i = rowOff + x;
          const lab = pixelLabels[i];
          if (x + 1 < w) {
            const rightLab = pixelLabels[i + 1];
            if (lab !== rightLab && (lab >= 0 || rightLab >= 0)) {
              const px = (x + 1) * scale;
              ctx.moveTo(px, y * scale);
              ctx.lineTo(px, (y + 1) * scale);
            }
          }
          if (y + 1 < h) {
            const downLab = pixelLabels[i + w];
            if (lab !== downLab && (lab >= 0 || downLab >= 0)) {
              const py = (y + 1) * scale;
              ctx.moveTo(x * scale, py);
              ctx.lineTo((x + 1) * scale, py);
            }
          }
        }
      }
      ctx.lineCap = "square";
      if (state.viewMode === "overlay") {
        ctx.strokeStyle = "rgba(12, 20, 17, 0.48)";
        ctx.lineWidth = 2.0;
        ctx.stroke();
        ctx.strokeStyle = "rgba(255, 252, 236, 0.94)";
        ctx.lineWidth = 1.05;
        ctx.stroke();
      } else {
        ctx.strokeStyle = "rgba(15, 24, 21, 0.48)";
        ctx.lineWidth = 1.1;
        ctx.stroke();
      }
    }
  }

  function renderAll() {
    renderControls();
    const ds = datasets[state.datasetKey];
    const tree = ds.trees[state.mode];
    const path = ds.paths[state.mode];

    alphaSlider.value = String(state.logAlpha);
    setMathNode(
      alphaVal,
      `${state.logAlpha.toFixed(1)}\\;(\\alpha = ${fmtAlphaTex(state.logAlpha)})`,
      `${state.logAlpha.toFixed(1)} (<i>α</i> = ${fmtAlphaHtml(state.logAlpha)})`,
    );

    const cut = bestCutLogAlpha(tree, state.logAlpha, true);
    renderCanvas(ds, cut);
    drawCutPathChart(pathSvg, path, state.logAlpha, cut, {
      height: 250,
      onSelectLogAlpha: (la) => {
        state.logAlpha = la;
        renderAll();
      },
    });

    note.className = `note-box${state.mode === "rosecut_t05" ? " amber" : ""}`;
    note.textContent = ds.description;

    const chips = [
      { label: "Regions", value: String(cut.nClusters), highlight: true },
      { label: "Valid Pixels", value: ds.nValid.toLocaleString() },
    ];
    if (ds.nMasked > 0) {
      chips.push({ label: "Masked (-1)", value: ds.nMasked.toLocaleString() });
    }
    if (ds.fieldId) {
      const purity = majorityPurity(cut.labels, ds.fieldId);
      chips.push({ label: "Field Purity", value: `${purity.toFixed(2)}%`, highlight: true });
    }
    chips.push({ label: "Rounds", value: String(tree.nRounds) });
    chips.push({ label: "Edges Scored", value: tree.edgesScored.toLocaleString() });
    makeChips(metrics, chips);
  }

  alphaSlider.addEventListener("input", () => {
    state.logAlpha = Number(alphaSlider.value);
    renderAll();
  });

  resetBtn.addEventListener("click", () => {
    state.logAlpha = 0;
    renderAll();
  });

  syncRange();
  renderAll();

  fetch("./data/denmark_128.json?v=14")
    .then((res) => (res.ok ? res.json() : null))
    .then((raw) => {
      if (raw) {
        datasets.denmark = prepareDenmarkDataset(raw);
        renderControls();
      }
    })
    .catch(() => {});
}

// =========================================================================
// Section 2: Conjugate Model Gallery
// =========================================================================
function initGallery(data) {
  const gallery = data.gallery;
  const specs = {
    nig: {
      title: "NIG",
      fullName: "NIG (Diagonal Normal-Inverse-Gamma)",
      badge: "Default · Adaptive Variance",
      badgeClass: "cut",
      genTex:
        "\\sigma_{c,j}^2 \\sim \\mathrm{InvGamma}(a_0, b_{0,j}),\\quad \\mu_{c,j} \\mid \\sigma_{c,j}^2 \\sim \\mathcal{N}(\\mu_{0,j}, \\sigma_{c,j}^2/\\kappa_0),\\quad x_{ij} \\sim \\mathcal{N}(\\mu_{c,j}, \\sigma_{c,j}^2)",
      genFallback: "σ_{c,j}² ~ InvGamma(a₀, b₀,j), μ_{c,j}|σ² ~ N(μ₀,j, σ²/κ₀), x_{ij} ~ N(μ_{c,j}, σ_{c,j}²)",
      margTex:
        "\\log p(X_c) = -\\frac{nD}{2}\\log(2\\pi) + D\\!\\left(\\log\\Gamma(a_n) - \\log\\Gamma(a_0) + \\tfrac{1}{2}\\log\\frac{\\kappa_0}{\\kappa_n}\\right) + \\sum_{j=1}^{D}\\!\\bigl(a_0\\log b_{0,j} - a_n\\log b_{n,j}\\bigr)",
      margFallback: "−(nD/2)log(2π) + D(log Γ(a_n) − log Γ(a₀) + ½ log(κ₀/κ_n)) + ∑_j (a₀ log b₀,j − a_n log b_{n,j})",
      symbolsHtml:
        '<strong>Symbols:</strong> cluster size <span class="math" data-tex="n"><i>n</i></span>, features <span class="math" data-tex="D"><i>D</i></span>, ' +
        'posterior shape <span class="math" data-tex="a_n = a_0 + \\tfrac{n}{2}"><i>a</i><sub><i>n</i></sub> = <i>a</i><sub>0</sub> + <i>n</i>/2</span>, ' +
        'posterior mean weight <span class="math" data-tex="\\kappa_n = \\kappa_0 + n"><i>κ</i><sub><i>n</i></sub> = <i>κ</i><sub>0</sub> + <i>n</i></span>, ' +
        'sufficient sums <span class="math" data-tex="s_j = \\sum_{i \\in c}(x_{ij}-\\mu_{0,j})"><i>s</i><sub><i>j</i></sub></span> &amp; ' +
        '<span class="math" data-tex="q_j = \\sum_{i \\in c}(x_{ij}-\\mu_{0,j})^2"><i>q</i><sub><i>j</i></sub></span>, ' +
        'posterior scale <span class="math" data-tex="b_{n,j} = b_{0,j} + \\tfrac{1}{2}(q_j - s_j^2/\\kappa_n)"><i>b</i><sub><i>n,j</i></sub></span>. ' +
        'Per-leaf constant <span class="math" data-tex="-\\tfrac{nD}{2}\\log(2\\pi)">−(<i>nD</i>/2)log(2<i>π</i>)</span> is omitted inside merge/cut DP for precision and restored into <span class="mono">log_score</span> so models compare directly on one exact Bayes-factor scale.',
      statsHtml:
        'Models continuous features where <strong>both mean and variance are unknown</strong> per cluster &amp; feature. <span class="mono">kappa0</span> controls mean shrinkage toward <span class="math" data-tex="\\mu_0"><i>μ</i><sub>0</sub></span>; <span class="mono">a0</span> / <span class="mono">b0</span> set the prior variance scale (<span class="math" data-tex="2D">2<i>D</i></span> additive floats: <span class="math" data-tex="s_j, q_j"><i>s</i><sub><i>j</i></sub>, <i>q</i><sub><i>j</i></sub></span>).',
      effectHtml:
        'Integrating out <span class="math" data-tex="(\\mu, \\sigma^2)">(<i>μ</i>, <i>σ</i><sup>2</sup>)</span> gives a Student-<i>t</i> predictive score. Merging a tight group with a wide cloud inflates <span class="math" data-tex="a_n \\log b_{n,j}"><i>a</i><sub><i>n</i></sub> log <i>b</i><sub><i>n,j</i></sub></span> sharply, preventing mismatched spreads from collapsing together.',
      plotHtml:
        'Default choice whenever feature noise differs across clusters or columns. The plot shows <span class="mono">rc.fit(..., model="nig").cut_k(3)</span> separating tight (<span class="math" data-tex="\\sigma=0.15">0.15</span>), medium (<span class="math" data-tex="0.38">0.38</span>), and wide (<span class="math" data-tex="1.05">1.05</span>) clouds cleanly.',
      code: `import rosecut as rc

# Unknown per-feature mean and variance
tree = rc.fit(X, model="nig", k=12)
labels = tree.cut(alpha=1.0)
labels_3 = tree.cut_k(3)`,
    },
    gaussian: {
      title: "Gaussian",
      fullName: "Gaussian (Isotropic · Known Noise)",
      badge: "Fastest Kernel · Fixed Variance",
      badgeClass: "cut-dp",
      genTex:
        "\\mu_c \\sim \\mathcal{N}(\\mu_0, \\tau^2 I),\\quad x_i \\mid \\mu_c \\sim \\mathcal{N}(\\mu_c, \\sigma^2 I),\\quad \\kappa = \\frac{\\sigma^2}{\\tau^2}",
      genFallback: "μ_c ~ N(μ₀, τ²I), x_i | μ_c ~ N(μ_c, σ²I), κ = σ²/τ²",
      margTex:
        "\\log p(X_c) = -\\frac{nD}{2}\\log(2\\pi\\sigma^2) - \\frac{1}{2\\sigma^2}\\sum_{i \\in c}\\|x_i - \\mu_0\\|^2 - \\frac{D}{2}\\log\\!\\left(1 + \\frac{n}{\\kappa}\\right) + \\frac{\\|s\\|^2}{2\\sigma^2(n + \\kappa)}",
      margFallback: "−(nD/2)log(2πσ²) − (1/2σ²)∑‖x_i−μ₀‖² − (D/2)log(1+n/κ) + ‖s‖²/(2σ²(n+κ))",
      symbolsHtml:
        '<strong>Symbols:</strong> shared known observation variance <span class="math" data-tex="\\sigma^2"><i>σ</i><sup>2</sup></span>, ' +
        'prior mean spread <span class="math" data-tex="\\tau^2"><i>τ</i><sup>2</sup></span>, ratio <span class="math" data-tex="\\kappa = \\sigma^2/\\tau^2"><i>κ</i> = <i>σ</i><sup>2</sup>/<i>τ</i><sup>2</sup></span>, ' +
        'vector sum <span class="math" data-tex="s = \\sum_{i \\in c}(x_i - \\mu_0)"><i>s</i></span>, squared norm <span class="math" data-tex="\\|s\\|^2">‖<i>s</i>‖<sup>2</sup></span>. ' +
        'Per-leaf terms <span class="math" data-tex="-\\tfrac{nD}{2}\\log(2\\pi\\sigma^2) - \\tfrac{1}{2\\sigma^2}\\sum\\|x_i-\\mu_0\\|^2">summing over leaves</span> cancel inside clustering and are added once as a scalar into <span class="mono">log_score</span> for exact cross-model comparison.',
      statsHtml:
        'Models spherical clusters sharing <strong>one fixed variance <span class="math" data-tex="\\sigma^2"><i>σ</i><sup>2</sup></span></strong>. Tracks only <span class="math" data-tex="(s, \\|s\\|^2)">(<i>s</i>, ‖<i>s</i>‖<sup>2</sup>)</span> (<span class="math" data-tex="D+1"><i>D</i>+1</span> floats); scoring a candidate merge <span class="math" data-tex="A \\cup B"><i>A</i> ∪ <i>B</i></span> takes just one dot product <span class="math" data-tex="s_A \\cdot s_B"><i>s</i><sub><i>A</i></sub> · <i>s</i><sub><i>B</i></sub></span>.',
      effectHtml:
        '<span class="math" data-tex="\\sigma^2"><i>σ</i><sup>2</sup></span> acts directly as a squared spatial/spectral resolution knob: smaller <span class="math" data-tex="\\sigma^2"><i>σ</i><sup>2</sup></span> fragments wide groups into finer pieces, while larger <span class="math" data-tex="\\sigma^2"><i>σ</i><sup>2</sup></span> encourages merging neighbors.',
      plotHtml:
        'Fastest kernel (~2–3× faster than NIG), ideal for <span class="math" data-tex="L_2"><i>L</i><sub>2</sub></span>-normalized satellite embeddings or uniformly scaled data like the 4 equal-spread (<span class="math" data-tex="\\sigma = 0.35">0.35</span>) clouds shown below.',
      code: `import rosecut as rc

model = rc.Gaussian(
    variance=0.2,
    prior_variance=40.0,
)
tree = rc.fit(
    X, model=model, k=10,
    standardize=False,
)
labels = tree.cut()`,
    },
    dirichlet_multinomial: {
      title: "DirichletMultinomial",
      fullName: "Dirichlet-Multinomial (Count Histograms)",
      badge: "Discrete Counts · Non-negative",
      badgeClass: "build",
      genTex:
        "\\theta_c \\sim \\mathrm{Dirichlet}(\\beta_1, \\dots, \\beta_D),\\quad x_i \\mid \\theta_c \\sim \\mathrm{Multinomial}(N_i, \\theta_c)",
      genFallback: "θ_c ~ Dirichlet(β₁,…,β_D), x_i | θ_c ~ Multinomial(N_i, θ_c)",
      margTex:
        "\\log p(X_c) = \\sum_{i \\in c}\\log\\frac{N_i!}{\\prod_{j=1}^{D}x_{ij}!} + \\log\\Gamma(\\beta_0) - \\log\\Gamma(\\beta_0 + S) + \\sum_{j=1}^{D}\\!\\bigl(\\log\\Gamma(\\beta_j + s_j) - \\log\\Gamma(\\beta_j)\\bigr)",
      margFallback: "∑ log(N_i!/∏x_ij!) + log Γ(β₀) − log Γ(β₀ + S) + ∑_j (log Γ(β_j + s_j) − log Γ(β_j))",
      symbolsHtml:
        '<strong>Symbols:</strong> Dirichlet prior concentrations <span class="math" data-tex="\\beta_j > 0"><i>β</i><sub><i>j</i></sub> &gt; 0</span> with sum ' +
        '<span class="math" data-tex="\\beta_0 = \\sum_{j=1}^D \\beta_j"><i>β</i><sub>0</sub></span>, cluster category totals <span class="math" data-tex="s_j = \\sum_{i \\in c} x_{ij}"><i>s</i><sub><i>j</i></sub></span>, ' +
        'and grand count sum <span class="math" data-tex="S = \\sum_{j=1}^D s_j"><i>S</i></span>. Row factorials <span class="math" data-tex="\\sum_{i}\\log(N_i!/\\prod_j x_{ij}!)">factorials</span> are summed into <span class="mono">log_leaf_const</span> so <span class="mono">log_score</span> is exact.',
      statsHtml:
        'Models non-negative integer or count histograms (word counts, species abundances, land-cover pixels). Hyperparameter <span class="mono">concentration</span> (<span class="math" data-tex="\\beta_j"><i>β</i><sub><i>j</i></sub></span>): small <span class="math" data-tex="\\beta_j < 1"><i>β</i><sub><i>j</i></sub> &lt; 1</span> favors sharp single-topic clusters; large <span class="math" data-tex="\\beta_j"><i>β</i><sub><i>j</i></sub></span> favors smoother mixes.',
      effectHtml:
        'Compares relative <strong>category proportions</strong> regardless of sample length <span class="math" data-tex="N_i"><i>N</i><sub><i>i</i></sub></span>. Two samples with similar topic ratios gain marginal evidence when merged; mixing distinct distributions lowers the Gamma-ratio score.',
      plotHtml:
        'Use on raw count tables without z-scoring (<span class="mono">standardize=False</span> is automatic). Each row below is one sample sorted by discovered cluster; stacked bar widths show its 4 category proportions (<span class="math" data-tex="c_0 \\dots c_3"><i>c</i><sub>0</sub>…<i>c</i><sub>3</sub></span>).',
      code: `import rosecut as rc

model = rc.DirichletMultinomial(
    concentration=0.5,
)
tree = rc.fit(counts, model=model, k=10)
labels = tree.cut()`,
    },
    beta_bernoulli: {
      title: "BetaBernoulli",
      fullName: "Beta-Bernoulli (Binary Indicators)",
      badge: "Binary [0, 1] Features",
      badgeClass: "build",
      genTex:
        "\\theta_{c,j} \\sim \\mathrm{Beta}(a_{0,j}, b_{0,j}),\\quad x_{ij} \\mid \\theta_{c,j} \\sim \\mathrm{Bernoulli}(\\theta_{c,j})",
      genFallback: "θ_{c,j} ~ Beta(a₀,j, b₀,j), x_{ij} | θ_{c,j} ~ Bernoulli(θ_{c,j})",
      margTex:
        "\\log p(X_c) = \\sum_{j=1}^{D} \\log \\frac{\\mathrm{B}(a_{0,j} + s_j,\\; b_{0,j} + n - s_j)}{\\mathrm{B}(a_{0,j},\\; b_{0,j})}",
      margFallback: "∑_j log[ B(a₀,j + s_j, b₀,j + n − s_j) / B(a₀,j, b₀,j) ]",
      symbolsHtml:
        '<strong>Symbols:</strong> Beta prior pseudo-counts <span class="math" data-tex="a_{0,j}, b_{0,j} > 0"><i>a</i><sub>0,<i>j</i></sub>, <i>b</i><sub>0,<i>j</i></sub></span> (ones &amp; zeros), ' +
        'cluster size <span class="math" data-tex="n"><i>n</i></span>, observed 1-counts <span class="math" data-tex="s_j = \\sum_{i \\in c} x_{ij}"><i>s</i><sub><i>j</i></sub></span>, ' +
        '0-counts <span class="math" data-tex="n - s_j"><i>n</i> − <i>s</i><sub><i>j</i></sub></span>, and Beta normalizer <span class="math" data-tex="\\mathrm{B}(a,b) = \\frac{\\Gamma(a)\\Gamma(b)}{\\Gamma(a+b)}">B(<i>a</i>,<i>b</i>)</span>.',
      statsHtml:
        'Models binary <span class="mono">{0, 1}</span> flags or independent probabilities in <span class="mono">[0, 1]</span>. Hyperparameters <span class="mono">a0</span> and <span class="mono">b0</span> set prior pseudo-counts (<span class="mono">0.5, 0.5</span> = Jeffreys prior; larger values pull cluster rates toward <span class="math" data-tex="a_0/(a_0+b_0)"><i>a</i><sub>0</sub>/(<i>a</i><sub>0</sub>+<i>b</i><sub>0</sub>)</span>).',
      effectHtml:
        'Rewards grouping rows whose binary attributes co-occur cleanly: when every row in a column is consistently <span class="mono">1</span> (or consistently <span class="mono">0</span>), <span class="math" data-tex="\\mathrm{B}(a_0 + s_j, b_0 + n - s_j)">B</span> stays sharply peaked and beats splitting into noisy mixed subsets.',
      plotHtml:
        'Ideal for tag matrices, survey checklists, or presence/absence ecological sites. Each row below is sorted by cluster, showing clean block-diagonal on/off patterns (dark = <span class="mono">1</span>, light = <span class="mono">0</span>).',
      code: `import rosecut as rc

model = rc.BetaBernoulli(a0=0.5, b0=0.5)
tree = rc.fit(binary_matrix, model=model, k=10)
labels = tree.cut()`,
    },
    composite: {
      title: "Composite",
      fullName: "Composite (Mixed Continuous + Count + Binary)",
      badge: "Multi-Modal · Single Rust Kernel",
      badgeClass: "cut",
      genTex:
        "X_c = \\bigl(X_c^{(1)}, \\dots, X_c^{(B)}\\bigr),\\quad X_c^{(b)} \\perp\\!\\!\\!\\perp X_c^{(b')} \\;\\text{given cluster } c",
      genFallback: "Disjoint column blocks b = 1…B, conditionally independent given cluster c",
      margTex:
        "\\log p(X_c) = \\sum_{b=1}^{B} \\log p_b\\!\\left(X_c^{(b)}\\right)",
      margFallback: "log p(X_c) = ∑_{b=1}^B log p_b(X_c^{(b)})",
      symbolsHtml:
        '<strong>Symbols:</strong> <span class="math" data-tex="B"><i>B</i></span> disjoint column blocks, ' +
        'slice data <span class="math" data-tex="X_c^{(b)}"><i>X</i><sub><i>c</i></sub><sup>(<i>b</i>)</sup></span> scored under its own conjugate model <span class="math" data-tex="m_b"><i>m</i><sub><i>b</i></sub></span> ' +
        '(<span class="mono">NIG</span>, <span class="mono">Gaussian</span>, <span class="mono">DirichletMultinomial</span>, or <span class="mono">BetaBernoulli</span>).',
      statsHtml:
        'Assigns each column range (<span class="mono">slice</span>, <span class="mono">(start, stop)</span>, or column list) to its native likelihood. Packs all <span class="math" data-tex="B"><i>B</i></span> blocks’ sufficient statistics contiguously in one flat buffer so parallel contractions run in one Rust kernel.',
      effectHtml:
        'Because log marginal likelihoods live on the <strong>exact same nat scale</strong>, summing <span class="math" data-tex="\\sum_b \\log p_b">∑<sub><i>b</i></sub> log <i>p</i><sub><i>b</i></sub></span> naturally balances continuous measurements, counts, and binary flags with zero arbitrary scaling heuristics.',
      plotHtml:
        'Use on heterogeneous tabular datasets. Below, rows are sorted by 3 clusters across 3 modalities: <span class="mono">cols 0–1</span> (NIG heatmap), <span class="mono">cols 2–4</span> (Dirichlet proportions), and <span class="mono">cols 5–6</span> (Beta-Bernoulli bits).',
      code: `import rosecut as rc

model = rc.Composite([
    (slice(0, 2), rc.NIG()),
    ((2, 5), rc.DirichletMultinomial(0.5)),
    ([5, 6], rc.BetaBernoulli(0.5, 0.5)),
])
tree = rc.fit(X_mixed, model=model, k=10)
labels = tree.cut_k(3)`,
    },
  };

  let activeKey = "nig";
  const pills = document.getElementById("g-model-pills");
  const modelInfoEl = document.getElementById("g-model-info");
  const modelNameEl = document.getElementById("g-model-name");
  const modelBadgeEl = document.getElementById("g-model-badge");
  const genMathEl = document.getElementById("g-gen-math");
  const margMathEl = document.getElementById("g-marg-math");
  const symbolsTextEl = document.getElementById("g-symbols-text");
  const statsTextEl = document.getElementById("g-stats-text");
  const effectTextEl = document.getElementById("g-effect-text");
  const plotTextEl = document.getElementById("g-plot-text");
  const svg = document.getElementById("g-viz-svg");
  const codeTitle = document.getElementById("g-code-title");
  const codeBody = document.getElementById("g-code-body");

  bindCopy(document.getElementById("g-copy-btn"), () => specs[activeKey].code);

  function render() {
    pills.innerHTML = "";
    for (const [key, spec] of Object.entries(specs)) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pill${activeKey === key ? " active" : ""}`;
      btn.textContent = spec.title;
      btn.addEventListener("click", () => {
        activeKey = key;
        render();
      });
      pills.appendChild(btn);
    }
    const spec = specs[activeKey];
    modelNameEl.textContent = spec.fullName;
    modelBadgeEl.className = `phase-badge ${spec.badgeClass}`;
    modelBadgeEl.textContent = spec.badge;
    setMathNode(genMathEl, spec.genTex, spec.genFallback);
    setMathNode(margMathEl, spec.margTex, spec.margFallback);
    symbolsTextEl.innerHTML = spec.symbolsHtml;
    statsTextEl.innerHTML = spec.statsHtml;
    effectTextEl.innerHTML = spec.effectHtml;
    plotTextEl.innerHTML = spec.plotHtml;
    renderMath(modelInfoEl);

    codeTitle.textContent = `${spec.title} · Python`;
    codeBody.textContent = spec.code;
    drawModelViz(svg, activeKey, gallery[activeKey]);
  }

  function drawModelViz(svgNode, key, payload) {
    svgNode.innerHTML = "";
    const W = 540;
    const H = 340;
    const headerAttrs = {
      "font-size": 10.5,
      "font-weight": 700,
      "font-family": "Inter, sans-serif",
      fill: "#34463f",
    };

    if (key === "nig" || key === "gaussian") {
      const padL = 40;
      const padR = 24;
      const padT = 36;
      const padB = 30;
      svgNode.appendChild(
        svgEl(
          "text",
          { x: padL, y: 20, "font-size": 11.5, "font-weight": 700, "font-family": "Inter, sans-serif", fill: "#18231f" },
          key === "nig" ? "NIG · 2D Heteroscedastic Clusters (cut_k = 3)" : "Gaussian · 2D Isotropic Clusters (4 clouds)",
        ),
      );
      svgNode.appendChild(
        svgEl("line", { x1: padL, y1: H - padB, x2: W - padR, y2: H - padB, stroke: "#d4ddd8", "stroke-width": 1 }),
      );
      svgNode.appendChild(
        svgEl("line", { x1: padL, y1: padT, x2: padL, y2: H - padB, stroke: "#d4ddd8", "stroke-width": 1 }),
      );
      svgNode.appendChild(
        svgEl("text", { x: (padL + W - padR) / 2, y: H - 10, "text-anchor": "middle", "font-size": 11, "font-style": "italic", "font-family": "STIX Two Text, Georgia, serif", fill: "#5f7069" }, "x₁"),
      );
      svgNode.appendChild(
        svgEl("text", { x: 18, y: (padT + H - padB) / 2, "text-anchor": "middle", "font-size": 11, "font-style": "italic", "font-family": "STIX Two Text, Georgia, serif", fill: "#5f7069" }, "x₂"),
      );

      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (const [px, py] of payload.points) {
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
      }
      const sx = (x) => padL + 10 + ((x - minX) / Math.max(1e-6, maxX - minX)) * (W - padL - padR - 20);
      const sy = (y) => H - padB - 10 - ((y - minY) / Math.max(1e-6, maxY - minY)) * (H - padT - padB - 20);
      for (let i = 0; i < payload.points.length; i += 1) {
        svgNode.appendChild(
          svgEl("circle", {
            cx: sx(payload.points[i][0]).toFixed(1),
            cy: sy(payload.points[i][1]).toFixed(1),
            r: 5,
            fill: colorForCluster(payload.labels[i]),
            stroke: "#ffffff",
            "stroke-width": 1.2,
          }),
        );
      }
      return;
    }

    const topPad = 38;
    const botPad = 14;

    if (key === "dirichlet_multinomial") {
      const rows = payload.counts;
      const barH = (H - topPad - botPad) / rows.length;
      const topicColors = ["#146b52", "#c87a2b", "#2e6f95", "#9e4770"];
      svgNode.appendChild(svgEl("text", { x: 14, y: 22, ...headerAttrs }, "Clus."));
      svgNode.appendChild(svgEl("text", { x: 52, y: 22, ...headerAttrs }, "Category Proportions"));
      topicColors.forEach((col, ti) => {
        const lx = 335 + ti * 46;
        svgNode.appendChild(svgEl("rect", { x: lx, y: 13, width: 10, height: 10, rx: 2, fill: col }));
        svgNode.appendChild(
          svgEl("text", { x: lx + 14, y: 22, "font-size": 10, "font-family": "JetBrains Mono, monospace", fill: "#5f7069" }, `c${ti}`),
        );
      });

      for (let r = 0; r < rows.length; r += 1) {
        const y = topPad + r * barH;
        const tot = rows[r].reduce((a, b) => a + b, 0) || 1;
        svgNode.appendChild(
          svgEl("rect", {
            x: 18,
            y,
            width: 14,
            height: Math.max(2, barH - 1),
            fill: colorForCluster(payload.labels[r]),
          }),
        );
        let xCursor = 52;
        const fullW = W - 70;
        for (let t = 0; t < rows[r].length; t += 1) {
          const bw = (rows[r][t] / tot) * fullW;
          svgNode.appendChild(
            svgEl("rect", {
              x: xCursor,
              y,
              width: Math.max(0.5, bw),
              height: Math.max(2, barH - 1),
              fill: topicColors[t],
            }),
          );
          xCursor += bw;
        }
      }
      return;
    }

    if (key === "beta_bernoulli") {
      const rows = payload.bits;
      const cols = rows[0].length;
      const cellH = (H - topPad - botPad) / rows.length;
      const cellW = (W - 72) / cols;
      svgNode.appendChild(svgEl("text", { x: 14, y: 22, ...headerAttrs }, "Clus."));
      svgNode.appendChild(svgEl("text", { x: 52, y: 22, ...headerAttrs }, `Binary Indicators (${cols} columns)`));
      svgNode.appendChild(svgEl("rect", { x: 386, y: 13, width: 10, height: 10, rx: 2, fill: "#146b52" }));
      svgNode.appendChild(svgEl("text", { x: 400, y: 22, "font-size": 10, "font-family": "Inter, sans-serif", fill: "#5f7069" }, "1 (on)"));
      svgNode.appendChild(svgEl("rect", { x: 454, y: 13, width: 10, height: 10, rx: 2, fill: "#e7ece9", stroke: "#c4d0ca" }));
      svgNode.appendChild(svgEl("text", { x: 468, y: 22, "font-size": 10, "font-family": "Inter, sans-serif", fill: "#5f7069" }, "0 (off)"));

      for (let r = 0; r < rows.length; r += 1) {
        const y = topPad + r * cellH;
        svgNode.appendChild(
          svgEl("rect", {
            x: 18,
            y,
            width: 14,
            height: Math.max(2, cellH - 1),
            fill: colorForCluster(payload.labels[r]),
          }),
        );
        for (let c = 0; c < cols; c += 1) {
          svgNode.appendChild(
            svgEl("rect", {
              x: 52 + c * cellW,
              y,
              width: cellW - 2,
              height: Math.max(2, cellH - 1),
              rx: 1.5,
              fill: rows[r][c] ? "#146b52" : "#e7ece9",
            }),
          );
        }
      }
      return;
    }

    // Composite: Cluster strip | NIG (0..1) | DirichletMultinomial (2..4) | BetaBernoulli (5..6)
    const rows = payload.labels.length;
    const rowH = (H - topPad - botPad) / rows;
    svgNode.appendChild(svgEl("text", { x: 14, y: 22, ...headerAttrs }, "Clus."));
    svgNode.appendChild(svgEl("text", { x: 44, y: 22, ...headerAttrs }, "NIG (0–1)"));
    svgNode.appendChild(svgEl("text", { x: 140, y: 22, ...headerAttrs }, "DirichletMult (2–4)"));
    svgNode.appendChild(svgEl("text", { x: 386, y: 22, ...headerAttrs }, "BetaBern (5–6)"));
    for (const sepX of [38, 130, 376]) {
      svgNode.appendChild(
        svgEl("line", { x1: sepX, y1: 10, x2: sepX, y2: H - botPad, stroke: "#d9e1dd", "stroke-dasharray": "3,3" }),
      );
    }

    for (let r = 0; r < rows; r += 1) {
      const y = topPad + r * rowH;
      const h = Math.max(2, rowH - 1);
      svgNode.appendChild(
        svgEl("rect", { x: 18, y, width: 12, height: h, fill: colorForCluster(payload.labels[r]) }),
      );
      for (let c = 0; c < 2; c += 1) {
        const v = Math.max(0, Math.min(1, (payload.cont[r][c] + 5) / 10));
        svgNode.appendChild(
          svgEl("rect", {
            x: 44 + c * 40,
            y,
            width: 36,
            height: h,
            fill: `hsl(162, 55%, ${Math.round(88 - v * 58)}%)`,
          }),
        );
      }
      const tot = payload.counts[r].reduce((a, b) => a + b, 0) || 1;
      let cx = 140;
      const countColors = ["#146b52", "#c87a2b", "#2e6f95"];
      for (let c = 0; c < 3; c += 1) {
        const bw = (payload.counts[r][c] / tot) * 224;
        svgNode.appendChild(
          svgEl("rect", { x: cx, y, width: bw, height: h, fill: countColors[c] }),
        );
        cx += bw;
      }
      for (let b = 0; b < 2; b += 1) {
        svgNode.appendChild(
          svgEl("rect", {
            x: 386 + b * 64,
            y,
            width: 58,
            height: h,
            fill: payload.bits[r][b] ? "#146b52" : "#e7ece9",
          }),
        );
      }
    }
  }

  render();
}

// =========================================================================
// Section 5: Benchmarks
// =========================================================================
function initBenchmarks(data) {
  const bm = data.benchmarks;
  const tabs = [
    ["tabular", "Tabular k-NN (10k & 50k)"],
    ["denmark_128", "128×128×64 Denmark Crop"],
    ["jutland_2m", "2M-Pixel Jutland Map"],
  ];

  let activeTab = "tabular";
  const pills = document.getElementById("b-tab-pills");
  const svg = document.getElementById("b-chart-svg");
  const note = document.getElementById("b-note");

  function render() {
    pills.innerHTML = "";
    for (const [key, label] of tabs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pill${activeTab === key ? " active" : ""}`;
      btn.textContent = label;
      btn.addEventListener("click", () => {
        activeTab = key;
        render();
      });
      pills.appendChild(btn);
    }

    svg.innerHTML = "";
    const W = 920;
    const H = 340;
    const padL = activeTab === "tabular" ? 130 : activeTab === "denmark_128" ? 210 : 190;
    const padR = activeTab === "denmark_128" ? 235 : activeTab === "jutland_2m" ? 210 : 215;
    const padT = 26;
    const padB = 34;

    if (activeTab === "tabular") {
      const rows = bm.tabular;
      const bandH = (H - padT - padB) / rows.length;
      const maxS = Math.max(...rows.map((r) => r.global_greedy_s));
      const logScale = (s) => Math.log10(s / 0.004) / Math.log10(maxS / 0.004);

      for (let i = 0; i < rows.length; i += 1) {
        const y0 = padT + i * bandH + 6;
        const row = rows[i];
        svg.appendChild(
          svgEl(
            "text",
            { x: padL - 12, y: y0 + 28, "text-anchor": "end", "font-size": 12.5, "font-weight": 600, fill: "#18231f" },
            row.label,
          ),
        );

        const bars = [
          ["Global Greedy (1t)", row.global_greedy_s, "#8c9b94"],
          ["RoseCut t=0 (1t)", row.rosecut_1t_s, "#c87a2b"],
          ["RoseCut t=0 (8t)", row.rosecut_8t_s, "#146b52"],
        ];
        bars.forEach(([lbl, val, col], bi) => {
          const bw = Math.max(8, logScale(val) * (W - padL - padR));
          const by = y0 + bi * 17;
          svg.appendChild(svgEl("rect", { x: padL, y: by, width: bw, height: 12, rx: 3, fill: col }));
          const speedup = row.global_greedy_s / val;
          const suffix = bi === 0 ? "" : ` (${speedup.toFixed(1)}×)`;
          svg.appendChild(
            svgEl(
              "text",
              { x: padL + bw + 8, y: by + 10, "font-size": 10.5, "font-family": "JetBrains Mono, monospace", fill: "#18231f" },
              `${lbl}: ${val.toFixed(4)}s${suffix}`,
            ),
          );
        });
      }
      note.textContent =
        "Log-scale fit time (shorter is faster). On 50,000 samples × 16 features, RoseCut scores 75× fewer edges than Rust Global Greedy (59.57M → 791k) and finishes in 46.6 ms on 8 threads.";
    } else if (activeTab === "denmark_128") {
      const rows = bm.denmark_128;
      const bandH = (H - padT - padB) / rows.length;
      const maxMs = Math.max(...rows.map((r) => r.ms));
      const logScale = (ms) => Math.log10(ms / 4.0) / Math.log10(maxMs / 4.0);

      rows.forEach((row, i) => {
        const y = padT + i * bandH + 10;
        const isRoseCut = row.label.startsWith("RoseCut");
        const bw = Math.max(10, logScale(row.ms) * (W - padL - padR));
        svg.appendChild(
          svgEl(
            "text",
            { x: padL - 12, y: y + 17, "text-anchor": "end", "font-size": 12, "font-weight": 600, fill: "#18231f" },
            row.label,
          ),
        );
        svg.appendChild(
          svgEl("rect", {
            x: padL,
            y,
            width: bw,
            height: 22,
            rx: 4,
            fill: isRoseCut ? "#146b52" : "#9aa8a1",
          }),
        );
        svg.appendChild(
          svgEl(
            "text",
            { x: padL + bw + 8, y: y + 15, "font-size": 11, "font-family": "JetBrains Mono, monospace", fill: "#18231f" },
            `${row.ms.toFixed(2)} ms · ${row.regions} regions (${row.purity.toFixed(2)}%)`,
          ),
        );
      });
      note.textContent =
        "Log-scale runtime on the 128×128×64 Danish crop: RoseCut (t = 0) matches the exact 235 parcels and 81.46% field purity in 8.10 ms (34.4× faster than same-engine Rust Global Greedy).";
    } else {
      const rows = bm.jutland_2m;
      const bandH = (H - padT - padB) / rows.length;
      const maxTot = Math.max(...rows.map((r) => r.s + r.startup_s));
      const linScale = (sec) => (sec / maxTot) * (W - padL - padR);

      rows.forEach((row, i) => {
        const y = padT + i * bandH + 10;
        const isRoseCut = row.label.startsWith("RoseCut");
        const mainW = linScale(row.s);
        const startW = linScale(row.startup_s);
        svg.appendChild(
          svgEl(
            "text",
            { x: padL - 12, y: y + 17, "text-anchor": "end", "font-size": 12, "font-weight": 600, fill: "#18231f" },
            row.label,
          ),
        );
        svg.appendChild(
          svgEl("rect", {
            x: padL,
            y,
            width: mainW,
            height: 22,
            rx: 4,
            fill: isRoseCut ? "#146b52" : "#8c9b94",
          }),
        );
        if (startW > 0.5) {
          svg.appendChild(
            svgEl("rect", {
              x: padL + mainW,
              y,
              width: startW,
              height: 22,
              rx: 3,
              fill: "#c87a2b",
            }),
          );
        }
        const startTxt = row.startup_s > 0 ? ` + ${row.startup_s.toFixed(2)}s worker spawn` : "";
        svg.appendChild(
          svgEl(
            "text",
            { x: padL + mainW + startW + 8, y: y + 15, "font-size": 11, "font-family": "JetBrains Mono, monospace", fill: "#18231f" },
            `${row.s.toFixed(3)}s${startTxt}`,
          ),
        );
      });
      note.textContent =
        "Linear runtime on 2,000,000 × 64 pixels (1.21 GiB RSS). Unlike a Python/NumPy multiprocessing baseline (which pays 1.93 s of OS process-spawn overhead on 16 processes), RoseCut runs Rayon threads in-process (0 s spawn) and re-cuts saved hierarchies in ~31 ms.";
    }
  }

  render();
}

// =========================================================================
// Boot
// =========================================================================
async function boot() {
  bindCopy(
    document.getElementById("copy-install-btn"),
    () => document.getElementById("install-cmd").textContent,
  );

  renderMath(document);
  window.addEventListener("load", () => renderMath(document));

  const res = await fetch("./data/examples.json?v=16");
  if (!res.ok) {
    throw new Error(`Failed to load ./data/examples.json (${res.status})`);
  }
  const examples = await res.json();
  initContraction(examples);
  initTabular(examples);
  initSpatialMaps(examples);
  initGallery(examples);
  initBenchmarks(examples);
  renderMath(document);
}

boot().catch((err) => {
  console.error(err);
});
