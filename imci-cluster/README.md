# IMCI Cluster

Quantum-inspired clustering and Gaussian quantum potential analysis. The
native implementation uses double precision and parallel gradient descent.

## Installation

```sh
python -m pip install imci-cluster
```

Requires CPython 3.10–3.13. Compatible wheels do not require Rust.

## Build from source

Source builds require Rust and a platform C toolchain. From this directory
in a virtual environment:

```sh
python -m pip install .
```

## Usage

```python
import numpy as np
from imci.cluster import QuantumClustering

rng = np.random.default_rng(42)
X = np.concatenate([rng.normal(-2, .15, (100, 2)),
                    rng.normal(2, .15, (100, 2))])
qc = QuantumClustering(sigma=0.5)
labels = qc.fit_predict(X)
centers = qc.cluster_centers_
```

The bandwidth `sigma` is expressed in the units of the input coordinates.
The model does not standardize features automatically. `predict` follows
new observations in the fitted potential and matches endpoints to known
cluster representatives. Label `-1` denotes an unresolved observation.
`predict(X, return_diagnostics=True)` returns the individual outcomes.

Training groups endpoints by connected components of a proximity graph.
Only each component's representative is tested for positive curvature.
Prediction instead requires an endpoint to be within the merge tolerance
of exactly one known representative. A transitive training component may
therefore contain observations that prediction does not assign to that
component. See [assignment](https://github.com/imci-research/imci-scientific/blob/main/imci-cluster/docs/methods.md#assignment).

Potential values and gradients can be evaluated directly:

```python
from imci.cluster import QuantumPotential

p = QuantumPotential(X, sigma=0.5)
values, gradients = p.evaluate(X[:10])
```

## CUDA fitting

On a machine with a compatible NVIDIA driver:

```sh
python -m pip install "imci-cluster[cuda12]"
```

The optional extra installs CuPy and CUDA runtime components on Linux
(x86-64 or AArch64) and Windows (AMD64). On other platforms it installs no
CUDA dependencies. For source installations use `python -m pip install
'.[cuda12]'` from this directory. GPU execution has been tested on Linux
x86-64 with an NVIDIA RTX 5090; other GPU and operating-system combinations
have not been validated.

```python
qc = QuantumClustering(sigma=0.5, device="cuda", backend="matrix")
labels = qc.fit_predict(X)
```

`device="cpu"` (default) uses the Rust implementation and requires no GPU
software. `device="cuda"` requires a working CUDA installation; `backend`
can be `"fused"`, `"matrix"`, or `"auto"`. Both CUDA paths use FP64. The
fused kernel performs an entire descent on the device; the matrix path
uses batched CuPy operations. Endpoint grouping and curvature classification
remain native Rust operations. Every stationary endpoint is rechecked by
its FP64 GPU evaluator; each accepted representative is also checked with
the independent native gradient. `predict`, `potential`, `gradient` and
`QuantumPotential` currently use Rust regardless of the fit backend.

### Backend calibration

Run calibration explicitly on each machine to measure its CPU and GPU:

```sh
python -m imci.cluster.calibrate
```

This benchmarks complete FP64 fits with the Rust, fused CUDA and matrix
CUDA backends and saves a local timing profile. Calibration is never run
implicitly. Specify the same worker count and requested batch size that
will be used for fitting, for example:

```sh
python -m imci.cluster.calibrate --workers 24 --batch-size 4096
```

Use `--sizes` and `--dimensions` to sample other workload shapes, and
`--repeats` to control the number of timed repetitions. Calibration may
be expensive on slow devices or large datasets. Use `--help` for options.
Profiles are local to the hardware, installed implementation, Python,
NumPy, CuPy, CUDA driver/runtime and execution settings. Recalibrate after
changing these or when the measured performance no longer reflects the
machine. Profiles are stored in the user's cache directory; set
`IMCI_CLUSTER_CALIBRATION_DIR` to use another directory.

`device="auto"` compares the measured CPU and GPU timings. Without a
matching profile it warns and uses Rust. `device="cuda", backend="auto"`
compares the two CUDA backends; without a matching profile it warns and
prefers the matrix backend if eligible. Explicit `backend="fused"` or
`"matrix"` overrides performance selection. Explicit CUDA requests never
switch to CPU. `device="cpu"` needs no calibration or CUDA installation.

The selector interpolates measured relative warm-fit timings over the
sampled sizes and dimensions, with a penalty for reduced live GPU batch
capacity. Outside the sampled grid it warns and uses boundary measurements;
small workloads below the sampled size range use CPU in automatic mode.
Calibration times are estimates, not performance guarantees: bandwidth,
convergence, initialization, other workloads and data geometry affect
runtime. Runtime errors during GPU execution are not silently ignored.
`backend_`, `device_` and `batch_size_` record the actual fit configuration.
`batch_size` bounds the requested CUDA query batch (default 4096); the
implementation may reduce it according to available memory.

CUDA support is experimental. The matrix formulation can lose precision
for extreme coordinate separations; the fused and CPU paths use relative
distance arithmetic. GPU and CPU operations can differ in rounding,
convergence near degenerate stationary points and cluster partitions. Explicit
backend selection is recommended for reproducible experiments.

## Bandwidth analysis

```python
from imci.cluster import scan_bandwidths

result = scan_bandwidths(X, [0.25, 0.5, 0.75, 1.0], device="cpu")
for interval in result.stable_intervals:
    print(interval.start, interval.end, interval.n_clusters, interval.min_ari)
```

Each bandwidth is fitted independently. The result contains partitions,
actual fitting backends, assignment coverage, adjacent membership links
and inclusion-maximal sampled intervals of partition agreement. Links
include unresolved observations (label `-1`); incomplete partitions cannot
form stable intervals. `analyze_bandwidths` accepts previously computed
`BandwidthPartition` objects without refitting. Stability is a diagnostic,
not an automatic bandwidth recommendation or a guarantee about unsampled
bandwidths. Equal cluster counts alone do not establish agreement.

## Documentation

[API reference](https://github.com/imci-research/imci-scientific/blob/main/imci-cluster/docs/api.md) ·
[Numerical methods](https://github.com/imci-research/imci-scientific/blob/main/imci-cluster/docs/methods.md) ·
[Validation results](https://github.com/imci-research/imci-scientific/blob/main/imci-cluster/docs/validation.md) ·
[Benchmarks](https://github.com/imci-research/imci-scientific/blob/main/imci-cluster/benchmarks/README.md) ·
[Release procedure](https://github.com/imci-research/imci-scientific/blob/main/imci-cluster/docs/release.md) ·
[Citation](https://github.com/imci-research/imci-scientific/blob/main/imci-cluster/CITATION.cff)

## License

Copyright 2026 Domenic Merenda. Distributed under the [But Not Amazon License,
version 1.0](https://github.com/imci-research/imci-scientific/blob/main/imci-cluster/LICENSE) (`LicenseRef-BNA-1.0`), a custom source-available license.
Third-party dependencies retain their respective licenses.
