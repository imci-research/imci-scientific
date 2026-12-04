# IMCI Scientific Computing

Rust-backed numerical libraries with Python interfaces, developed at the
[Institute for Mathematical and Computational Inquiry](https://imci-research.org).

## Libraries

| Library | Distribution | Python namespace |
| --- | --- | --- |
| [Landscape](https://github.com/imci-research/imci-scientific/tree/main/imci-landscape/) | `imci-landscape` | `imci.landscape` |
| [Cluster](https://github.com/imci-research/imci-scientific/tree/main/imci-cluster/) | `imci-cluster` | `imci.cluster` |
| [Assign](https://github.com/imci-research/imci-scientific/tree/main/imci-assign/) | `imci-assign` | `imci.assign` |

Landscape provides parallel stationary-point discovery and classification for
real multivariate potentials. See its [documentation](https://github.com/imci-research/imci-scientific/blob/main/imci-landscape/README.md),
[numerical methods](https://github.com/imci-research/imci-scientific/blob/main/imci-landscape/docs/methods.md) and
[validation results](https://github.com/imci-research/imci-scientific/blob/main/imci-landscape/docs/validation.md).

Cluster implements Gaussian quantum clustering, with parallel CPU fitting,
optional CUDA fitting and sampled bandwidth analysis. See its
[documentation](https://github.com/imci-research/imci-scientific/blob/main/imci-cluster/README.md) and
[numerical methods](https://github.com/imci-research/imci-scientific/blob/main/imci-cluster/docs/methods.md).

Assign provides sparse fixed-occupancy assignment under a weighted migration
budget, including squared-Euclidean candidate generation, optional CUDA
acceleration and numerical objective bounds. See its
[documentation](https://github.com/imci-research/imci-scientific/blob/main/imci-assign/README.md).

The Rust workspace contains the shared `imci-core` crate and the specialized
numerical crates under `crates/`. Each Python distribution has its own package
manifest, documentation, tests, benchmarks and citation metadata.

## Installation

Install all three libraries with one command:

```sh
python -m pip install imci-scientific
```

The umbrella distribution installs the 1.x versions of Landscape, Cluster and Assign.
Individual libraries can also be installed independently:

```sh
python -m pip install imci-landscape
python -m pip install imci-cluster
python -m pip install imci-assign
```

For optional NVIDIA CUDA acceleration in Cluster and Assign:

```sh
python -m pip install "imci-scientific[cuda12]"
python -m imci.cluster.calibrate
```

Calibration is explicit; fitting never initiates a benchmark. CPU operation
requires neither CUDA nor calibration. See the individual library documentation
for supported platforms and GPU requirements. Compatible prebuilt wheels do
not require Rust.

## License

Copyright 2026 Domenic Merenda. Distributed under the
[But Not Amazon License, version 1.0](https://github.com/imci-research/imci-scientific/blob/main/LICENSE) (`LicenseRef-BNA-1.0`), a custom
source-available license. Third-party dependencies retain their respective
licenses.
