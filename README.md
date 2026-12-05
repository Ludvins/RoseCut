# RoseCut

**Parallel Bayesian hierarchical clustering on sparse graphs with exact optimal tree cuts — implemented in Rust with Python bindings.**

[![CI](https://github.com/Ludvins/RoseCut/actions/workflows/ci.yml/badge.svg)](https://github.com/Ludvins/RoseCut/actions/workflows/ci.yml)
[![Interactive Examples](https://img.shields.io/badge/Live_Examples-ludvins.github.io%2FRoseCut-146b52)](https://ludvins.github.io/RoseCut/)

**[Interactive Examples & Rose-Tree Explorer →](https://ludvins.github.io/RoseCut/)** (live $O(N)$ cuts in the browser, source in [`docs/`](docs/))

RoseCut generalizes parallel Bayesian hierarchical clustering (BHC) and Bayesian Rose Trees from spatial rasters to **arbitrary data**: tabular feature matrices, embedding clouds, 2D/3D masked grids, count histograms, binary vectors, mixed-type tables, and explicit sparse graphs.

---

## How RoseCut Works

Standard global greedy BHC merges one pair at a time ($O(N^2)$ initial comparisons, sequential heap updates). RoseCut replaces that sequential bottleneck with two decoupled stages:

1. **Parallel Borůvka-style Rose-Tree Contraction (`src/engine.rs`)**
   - On a sparse neighborhood graph $G_t = (V_t, E_t)$, all edges are scored in parallel using conjugate Bayesian log-odds $\rho(A, B) = \log W(A \cup B) - \log Z(A) - \log Z(B)$.
   - Every active region selects its best neighbor in parallel from a CSR incidence index.
   - Connected components of chosen links are found in parallel via lock-free Union-Find and reduced into **multi-child rose-tree parents** concurrently, contracting the graph in at most $\lceil \log_2 N \rceil$ rounds.
   - Feature sufficient statistics live in ping-pong frontier buffers and are freed after each round; only the compact tree topology (`parents`, `weights`, `levels`) is kept.

2. **Exact $O(N)$ Dynamic-Programming Tree Cut (`src/cut.rs`)**
   - A single bottom-up pass compares keeping each parent node against the best split across its children, returning the exact MAP partition within the saved rose tree.
   - Re-cutting at any concentration $\alpha$ (`tree.cut(alpha=...)`), searching for a target cluster count (`tree.cut_k(k)`), or sweeping a full multi-scale path (`tree.cut_path()`) runs in $O(N)$ without touching the original features or refitting.

### Construction Modes

| Mode | Rule | Tradeoff |
| --- | --- | --- |
| `"rosecut"` *(default)* | Parallel Borůvka-style rose-tree contraction until each connected component reaches one root. With default `threshold=0.0`, contracts unconditionally every round; with `threshold > 0` (e.g. `0.5`), contracts edges with $r > \text{threshold}$ first before completing unconditionally ($t = 0$) to one root per component. | At `threshold=0.0`, guarantees **$\le \lceil \log_2 N \rceil$ rounds** and a complete multi-scale hierarchy. Raising `threshold > 0` prevents weak negative-odds links from chaining across unequal clusters early while still retaining a single-root hierarchy for `cut(alpha)` and `cut_k(k)`. |
| `"global_greedy"` | Serial global max-heap greedy BHC (`Algorithm 1`, default `threshold=0.5`; pass `threshold=0.0` to build a full binary tree) using the exact same Rust models and graph builders. | Reproduces classical serial global-heap BHC cleanly as an apples-to-apples baseline against parallel rose-tree contraction. |

---

## Installation

### From GitHub (requires a Rust toolchain $\ge 1.85$)

```bash
pip install "git+https://github.com/Ludvins/RoseCut.git"
```

### Local Development Build

```bash
git clone https://github.com/Ludvins/RoseCut.git
cd RoseCut
pip install maturin numpy scipy scikit-learn pytest ruff
maturin build --release -i python
pip install --no-deps --force-reinstall target/wheels/rosecut-*.whl
```

---

## Quickstart

### 1. Tabular or Embedding Data (Automatic k-NN + Normal-Inverse-Gamma)

```python
import numpy as np
import rosecut as rc

X = np.random.default_rng(0).normal(size=(5000, 16))
tree = rc.fit(X)                  # default: model="nig", mode="rosecut", threshold=0.0, k=15
labels = tree.cut(alpha=1.0)      # exact MAP cut in the saved rose tree

# Explore other granularities in O(N) time without refitting
labels_20 = tree.cut_k(20)
summary = tree.cut_path(n_steps=15)
```

### 2. 2D Images and 3D Volumes (Direct Rust Grid Builder + Masks)

```python
import numpy as np
import rosecut as rc

image = np.random.default_rng(1).normal(size=(256, 256, 64))
valid_mask = np.ones((256, 256), dtype=bool)
valid_mask[:16, :16] = False

tree = rc.fit_grid(image, mask=valid_mask, connectivity=4, model="gaussian")
regions = tree.cut(alpha=1.0)     # shape (256, 256); masked pixels are -1
```

### 3. Explicit Sparse Graphs (Edge Lists or SciPy CSR)

```python
from scipy import sparse
import rosecut as rc

tree = rc.fit(X, edges=(u, v), model="gaussian")
# or from any SciPy sparse adjacency matrix:
tree = rc.fit(X, edges=sparse_adj, model="nig")
```

### 4. Mixed-Type Data (`Composite` Conjugate Model)

```python
import rosecut as rc

model = rc.Composite([
    (slice(0, 4), rc.NIG()),                         # continuous measurements
    ((4, 10), rc.DirichletMultinomial(0.5)),         # count / histogram columns
    ([10, 11, 12], rc.BetaBernoulli(0.5, 0.5)),      # binary indicator flags
])
tree = rc.fit(X_mixed, model=model, k=15)
labels = tree.cut_k(5)
```

### 5. Scikit-Learn Compatible Estimator & SciPy Dendrograms

```python
from scipy.cluster.hierarchy import dendrogram
import rosecut as rc

est = rc.RoseCut(model="nig", n_clusters=10, k=15)
labels = est.fit_predict(X)

# Convert any fitted Hierarchy to a valid SciPy (N - 1, 4) linkage matrix
Z = est.hierarchy_.to_scipy_linkage()
dendrogram(Z)
```

---

## Conjugate Likelihood Models

| Model | Data Domain | Sufficient Statistics | Notes |
| --- | --- | --- | --- |
| `NIG` (`"nig"`, default) | Continuous $\mathbb{R}^D$ | $(n, \sum x, \sum x^2)$ | Diagonal Normal-Inverse-Gamma with unknown per-feature mean & variance; handles heteroscedastic clusters out of the box. |
| `Gaussian` (`"gaussian"`) | Continuous $\mathbb{R}^D$ | $(n, \sum x, \|\sum x\|^2)$ | Fastest kernel; ideal for standardized embeddings or fixed noise scale $\sigma^2$. |
| `DirichletMultinomial` (`"dirichlet_multinomial"`) | Non-negative counts $\mathbb{R}_{\ge 0}^D$ | $(\sum x, \sum_j \sum x_j)$ | Topic/token counts, histograms, species abundance vectors. |
| `BetaBernoulli` (`"beta_bernoulli"`) | Binary / $[0, 1]^D$ | $(n, \sum x)$ | Presence/absence vectors and binary attributes. |
| `Composite` | Mixed blocks | Concatenated block stats | Sums exact log marginal likelihoods across disjoint column blocks. |

---

## Benchmarks

Measured on Windows 11 (`x86_64`, 8 cores / 16 hardware threads, Python 3.14.10, `--release` build) via [`benchmarks/benchmark.py`](benchmarks/benchmark.py). Because `mode="global_greedy"` shares the exact same Rust likelihood kernels and graph representation, 1-thread timings isolate pure **algorithmic** speedup (parallel rose-tree contraction vs. global max-heap rescoring), while 8-thread timings add **multicore** speedup.

### Isolated Tabular k-NN Comparison ($D = 16$, $k = 15$, 20 planted clusters, ARI = 1.0000)

| Samples ($N$) | Model | Mode (Threads) | Edges Scored | Fit Time | Speedup vs. Rust Global Greedy |
| ---: | --- | --- | ---: | ---: | ---: |
| 10,000 | `NIG` | `global_greedy` (1t) | 2,466,917 | 0.7659 s | 1.00× |
| 10,000 | `NIG` | `rosecut` `t=0` (1t) | 138,181 | 0.0287 s | **26.72×** (algorithmic) |
| 10,000 | `NIG` | `rosecut` `t=0` (8t) | 138,181 | 0.0101 s | **76.13×** (total) |
| 10,000 | `NIG` | `rosecut` `t=0.5` (8t) | 138,181 | 0.0106 s | **72.47×** (total) |
| 10,000 | `Gaussian` | `global_greedy` (1t) | 2,094,831 | 0.3471 s | 1.00× |
| 10,000 | `Gaussian` | `rosecut` `t=0` (1t) | 114,747 | 0.0115 s | **30.15×** (algorithmic) |
| 10,000 | `Gaussian` | `rosecut` `t=0` (8t) | 114,747 | 0.0077 s | **45.21×** (total) |
| 50,000 | `NIG` | `global_greedy` (1t) | 59,565,455 | 27.7370 s | 1.00× |
| 50,000 | `NIG` | `rosecut` `t=0` (1t) | 790,666 | 0.1668 s | **166.25×** (algorithmic) |
| 50,000 | `NIG` | `rosecut` `t=0` (8t) | 790,666 | 0.0466 s | **595.69×** (total) |
| 50,000 | `NIG` | `rosecut` `t=0.5` (8t) | 790,666 | 0.0460 s | **602.85×** (total) |
| 50,000 | `Gaussian` | `global_greedy` (1t) | 46,520,330 | 13.6259 s | 1.00× |
| 50,000 | `Gaussian` | `rosecut` `t=0` (1t) | 587,233 | 0.0587 s | **232.16×** (algorithmic) |
| 50,000 | `Gaussian` | `rosecut` `t=0` (8t) | 587,233 | 0.0263 s | **517.95×** (total) |
| 50,000 | `Gaussian` | `rosecut` `t=0.5` (8t) | 587,233 | 0.0267 s | **511.05×** (total) |

*k-NN graph construction took 0.019 s ($N = 10{,}000$) and 0.277 s ($N = 50{,}000$).*

### 128 × 128 × 64 Danish AlphaEarth Crop (`Gaussian`, $\sigma^2=\tau^2=1, \alpha=1$)

| Implementation | Edges Scored | Regions | Field Purity | Median Runtime | vs. Rust Global Greedy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial global greedy (Python/NumPy baseline) | 1,496,860 | 61 | 54.4% | 5,844 ms | — |
| Python/NumPy baseline (`rosecut` `t=0`, 1w / 4w incl. startup) | 41,314 | 235 | 81.5% | 206 ms / 1,275 ms | — |
| **RoseCut `global_greedy` (1 thread)** | **1,496,860** | **61** | **54.43%** | **279.03 ms** | **1.00×** |
| **RoseCut `rosecut` `t=0` (1 / 8 threads)** | **41,314** | **235** | **81.46%** | **11.74 ms / 8.10 ms** | **23.8× / 34.4×** |
| **RoseCut `rosecut` `t=0.5` (1 / 8 threads)** | **41,724** | **200** | **79.03%** | **11.99 ms / 7.99 ms** | **23.3× / 34.9×** |

### 2,000,000-Pixel (1000 × 2000 × 64) Jutland Map (`Gaussian`, $\sigma^2=\tau^2=1, \alpha=1$)

| Implementation | Threads / Workers | Fit + Cut | Worker Startup | Units | Field / Crop Purity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python/NumPy baseline (`rosecut` `t=0`) | 1 | 5.088 s | 0.000 s | 13,478 | 80.01% / 91.66% |
| Python/NumPy baseline (`rosecut` `t=0`) | 4 | 3.129 s | 1.130 s | 13,478 | 80.01% / 91.66% |
| Python/NumPy baseline (`rosecut` `t=0`) | 16 | 2.848 s | 1.929 s | 13,478 | 80.01% / 91.66% |
| **RoseCut `rosecut` (`t=0`)** | **1** | **1.589 s** | **0.000 s** | **13,478** | **80.01% / 91.66%** |
| **RoseCut `rosecut` (`t=0`)** | **4** | **1.078 s** | **0.000 s** | **13,478** | **80.01% / 91.66%** |
| **RoseCut `rosecut` (`t=0`)** | **8** | **1.037 s** | **0.000 s** | **13,478** | **80.01% / 91.66%** |
| **RoseCut `rosecut` (`t=0.5`)** | **8** | **1.047 s** | **0.000 s** | **11,152** | **75.31% / 90.53%** |

*Re-cutting the 2M-pixel saved hierarchy (`tree.cut(...)`) takes ~30–34 ms. Serial `mode="global_greedy"` at 2M pixels exceeds 180 s due to superlinear rescoring of high-degree merged regions (opt-in via `--with-greedy-2m`).*

---

## Development & Verification

```bash
# Pure Rust formatting, lints, and unit tests
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --features python -- -D warnings
cargo test --no-default-features

# Python linting & full test suite
ruff check python tests benchmarks docs/build_examples.py
pytest -v
```

---

## Background & References

- Heller & Ghahramani (2005), *Bayesian Hierarchical Clustering*
- Blundell, Teh & Heller (2010), *Bayesian Rose Trees*
- *Adaptive Land Units from Earth Embeddings* ([arXiv:2611.01050](https://arxiv.org/html/2611.01050v1))

## License

MIT — see [LICENSE](LICENSE).
