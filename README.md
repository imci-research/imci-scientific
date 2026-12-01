# IMCI Scientific Computing

Rust-backed numerical libraries with Python interfaces, developed at the
[Institute for Mathematical and Computational Inquiry](https://imci-research.org).

## Libraries

| Library | Distribution | Python namespace |
| --- | --- | --- |
| [Landscape](imci-landscape/) | `imci-landscape` | `imci.landscape` |

Landscape provides parallel stationary-point discovery and classification for
real multivariate potentials. See its [documentation](imci-landscape/README.md),
[numerical methods](imci-landscape/docs/methods.md) and
[validation results](imci-landscape/docs/validation.md).

The Rust workspace contains the shared `imci-core` crate and the specialized
numerical crates under `crates/`. Each Python distribution has its own package
manifest, documentation, tests, benchmarks and citation metadata.

## Installation

After publication to PyPI, install individual libraries by distribution name:

```sh
python -m pip install imci-landscape
```

See [Landscape installation](imci-landscape/README.md#installation) for wheel
and source installation, and [Contributing](CONTRIBUTING.md) for development
setup. Prebuilt wheels do not require Rust.

## License

Copyright 2026 Domenic Merenda. Distributed under the
[But Not Amazon License, version 1.0](LICENSE) (`LicenseRef-BNA-1.0`), a custom
source-available license. Third-party dependencies retain their respective
licenses.
