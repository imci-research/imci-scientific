# Release procedure

Assign uses an independent Rust workspace and checked-in Cargo.lock.
Do not regenerate the lockfile during a release build. Release builds
use Rust 1.100.1, the rust-docs component, and Maturin 1.16.0.
The [production build workflow](https://github.com/imci-research/imci-scientific/blob/main/.github/workflows/build-assign.yml)
builds twenty wheels for CPython 3.10–3.13 across Linux x86-64 and
AArch64 (manylinux_2_28), macOS Intel and ARM64, and Windows AMD64.
The Linux x86-64 Python 3.13 job also builds and tests the source
distribution. The build script copies the toolchain's standard-library
notices and verifies distribution contents, wheel compatibility,
licenses, and installed CPU tests. Test CUDA separately on supported
hardware using the [validation runner](../benchmarks/README.md#cuda-release-validation).

For version 1.0.0, the approved distribution build is
[run 47426208606](https://github.com/imci-research/imci-scientific/actions/runs/47426208606),
commit 82b508f934f313197c73693ce0d6a1da987d338c, attempt 1.
The [Assign checksum manifest](https://github.com/imci-research/imci-scientific/blob/main/.github/release-manifests/assign-1.0.0.sha256)
records the twenty wheels and one source distribution; the
[Scientific 1.1.0 checksum manifest](https://github.com/imci-research/imci-scientific/blob/main/.github/release-manifests/scientific-1.1.0.sha256)
records the umbrella wheel and source distribution.

Publish only the verified distributions using the manual
[Publish Assign to PyPI](https://github.com/imci-research/imci-scientific/actions/workflows/publish-assign.yml)
workflow on main. The Trusted Publisher uses owner imci-research,
repository imci-scientific, workflow publish-assign.yml, and environment
pypi-assign. After successful publication, run
[Publish Scientific to PyPI](https://github.com/imci-research/imci-scientific/actions/workflows/publish-scientific.yml).
The latter checks the complete published Assign inventory against its
manifest before uploading Scientific. Neither workflow rebuilds artifacts.
After publication, verify installation and namespace coexistence in a
clean environment. Update citation metadata with a version DOI if one
is assigned.

Repository documentation may evolve after an audited build. Such edits
do not modify or authorize substitution of the approved distribution
files. For a subsequent release, build and audit new distributions
and update the version-specific manifests and publication controls.

See also the [repository release policy](../../RELEASING.md).
