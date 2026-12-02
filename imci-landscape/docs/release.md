# Release procedure

The workspace lockfile is checked in. Do not regenerate it as part of a
release build. Release validation uses Rust 1.100.1. From `imci-landscape/`
in a clean checkout, use that toolchain with the `rust-docs` component
installed and refresh the standard-library notices before building:

```sh
python -c "from pathlib import Path; import subprocess, shutil; root = Path(subprocess.check_output(['rustc', '--print', 'sysroot'], text=True).strip()); shutil.copyfile(root / 'share/doc/rust/COPYRIGHT-library.html', 'RUST_STANDARD_LIBRARY_NOTICES.html')"
```

The checked-in notice comes from Rust 1.100.1 (aarch64-apple-darwin).
When redistributing binaries built with another toolchain, collect the
notice from that toolchain and review its license terms. The compiler
itself is not distributed with the package.

Build and test in an active virtual environment:

```sh
python -m pip install maturin numpy scipy pytest
cargo test --locked -p imci-core -p imci-landscape
maturin build --release --locked --sdist --out dist
python -m pip install --no-deps --no-index --find-links dist imci-landscape==1.0.0
python -m pytest -q -rs
```

Reinstall from the generated source archive using its exact filename, then
repeat the Python tests:

```sh
python -m pip install --force-reinstall --no-deps dist/imci_landscape-1.0.0.tar.gz
python -m pytest -q -rs
```

The initial release has 158 Python tests; all must pass without skips.
Verify that the wheel and source distribution contain the unmodified
BNA-1.0 license, `THIRD_PARTY_NOTICES.txt`, and
`RUST_STANDARD_LIBRARY_NOTICES.html`. The CI
workflow tests the native wheel on Linux, macOS and Windows with Python
3.10 and 3.13. The wheels produced by validation jobs are not automatically
published; their compatibility tags must be reviewed before distribution.

Before publication:

1. Verify the repository ownership and final package name. Run the entire
   CI matrix and inspect the artifacts.
2. Review all resolved third-party Rust dependency licenses and copyright
   notices, including transitive dependencies compiled into the extension.
   Include required notices and license texts in distributions. The project
   license does not replace third-party terms. `cargo metadata --locked`
   and the local registry sources can be used to inventory these obligations.
   Review the Rust standard-library copyright notices for the release toolchain,
   any additional upstream attributions in the crate sources, and the licenses
   of libraries introduced by platform-specific wheel repair. On macOS,
   the local ARM64 extension linked only to the OS-provided libiconv and
   libSystem libraries; inspect the final wheels independently.
3. Build and test portable wheels for the platforms and Python versions
   advertised, including appropriate manylinux builds for Linux. A locally
   built Linux wheel is not necessarily suitable for PyPI. Build the source distribution with `maturin build --release --locked --sdist`
   and test installation in a clean environment, including the shared Rust
   path dependencies and license files.
4. Check package metadata, license files and distribution contents before
   uploading. Do not label the software Apache-2.0 or OSI-approved open source.
5. Create the `landscape-v1.0.0` tag and release only after validation. Deposit the
   release in Zenodo and record the assigned version DOI in the citation
   metadata and release notes.

Update `CITATION.cff` with the version DOI when available.

## Release builds

The Build Landscape release workflow produces CPython 3.10–3.13 wheels
for Linux x86-64 and AArch64 (manylinux 2.28), macOS Intel and ARM64, and
Windows x64. It builds with Rust 1.100.1 and Maturin 1.16.0. The Linux
x86-64 Python 3.13 job also builds and installs the source distribution.
Every wheel is tested, checked with Twine and inspected for native imports.
The workflow rejects additional bundled shared libraries. Inspect the
build reports for platform-specific linkage before redistribution.
Publish only the validated, reviewed artifacts after all release jobs succeed.

## PyPI publication

Attach the reviewed wheels and source distribution to the GitHub release.
Record their SHA-256 checksums in
`.github/release-manifests/landscape-<version>.sha256` at the repository root.
The manifest must contain only the distribution files, not the checksum
manifest itself. Review the hashes against the build reports before committing.

From the Actions tab, manually run Publish Landscape to PyPI on the main
branch with the release version (for example, 1.0.0). The verification job
checks the published asset inventory, SHA-256 hashes and distribution metadata.
The publishing job uses PyPI Trusted Publishing and the pypi environment to
upload the verified files without rebuilding them. No long-lived API token is
required. The GitHub publisher on PyPI must be configured for
imci-research/imci-scientific, publish-landscape.yml and pypi.
