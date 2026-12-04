# Development

## Prerequisites

- Python 3.10 or later.
- A stable [Rust toolchain](https://rustup.rs/), including Cargo and rustfmt.
- A native build toolchain: Xcode command-line tools on macOS, a C compiler and linker on Linux, or Visual Studio Build Tools with C++ support on Windows (MSVC).

## Environment

From the repository root, create a virtual environment using Python:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e "./imci-landscape[dev,benchmark]" -e "./imci-cluster[dev,benchmark]"
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.
The `benchmark` extra is optional for routine testing.

With [uv](https://docs.astral.sh/uv/), the equivalent setup is:

```sh
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e "./imci-landscape[dev,benchmark]" -e "./imci-cluster[dev,benchmark]"
```

On Windows, use the PowerShell activation command above. Runtime and optional
dependencies are declared in the package's `pyproject.toml`.

## Tests

From the workspace root:

```sh
cargo test --locked -p imci-core -p imci-landscape -p imci-cluster
cargo fmt --all -- --check
cd imci-landscape
maturin develop --release --locked
python -m pytest -q -rs
cd ../imci-cluster
maturin develop --release --locked
python -m pytest -q -rs
```

Cluster CUDA tests require a compatible NVIDIA device and the `cuda12`
extra. On CPU-only hosts, select `-k "not test_gpu_"` to run CPU tests
without CUDA skips.

Use `uvx ruff format imci-landscape/python imci-landscape/tests imci-landscape/benchmarks`
from the workspace root to format Python files. Use `cargo fmt --all` for Rust.

See [benchmark instructions](imci-landscape/benchmarks/README.md) and the
[release procedure](imci-landscape/docs/release.md) for reproducibility and
packaging. Retain the checked-in workspace lockfile for release builds.

## Documentation convention

Each numerical library maintains a README for installation, usage and scope,
an API reference (`docs/api.md`), a numerical methods document
(`docs/methods.md`), validation results (`docs/validation.md`), and a release
procedure (`docs/release.md`). Benchmark commands and experimental controls
belong in `benchmarks/README.md`; retained machine-readable results, when
appropriate, belong in `benchmarks/results/`. Include `CITATION.cff` and
regression tests. Link documentation, methods, validation and benchmarks
from the root README and link the API and release procedure from each
library README.

Methods documents state the mathematical problem, algorithms, numerical
semantics and limitations. Validation reports distinguish correctness
checks from performance measurements and record the tested commit, hardware,
software versions, fixtures, baselines, accuracy metrics, timing scope,
reproduction commands or artifact provenance, and known limitations where
available. Do not equate heuristic numerical bounds with certificates, or
compare unmatched workloads as equivalent speedups. Keep original results
and checksums for audited distributions immutable; subsequent documentation
changes do not alter published or approved artifacts.

## Releases

Follow the [repository release policy](RELEASING.md). Maintain a package
changelog and version-qualified source tags. Publish reviewed distributions
through PyPI rather than duplicating binary assets in GitHub Releases.
