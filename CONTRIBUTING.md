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
