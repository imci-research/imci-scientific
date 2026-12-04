# Release procedure

Build CPython 3.10–3.13 wheels for Linux x86-64 and AArch64 (manylinux_2_28),
macOS Intel and ARM64, and Windows AMD64 using the manually triggered
`Build Cluster and Scientific distributions` workflow. Build one source distribution
on Linux x86-64 with CPython 3.13.

The build script verifies wheel compatibility, metadata, native linkage,
SBOM and license files; installs and tests the wheel without CUDA; and
reinstalls and tests the source distribution. No CUDA runtime libraries are
bundled in the wheels. Test GPU execution separately on a supported host. Run manual calibration
and compare automatic selection with held-out explicit backend timings.
Review both CPU and GPU test reports, the full distribution inventories,
license and notice files, and the rendered project description before
creating a release. Record checksums for the exact approved distributions.

Check that the two Python namespaces coexist and retain existing release
source tags and checksum manifests unchanged. A build artifact is not a
published release. Distribution requires separate approval of the source,
metadata, dependency licenses and relevant intellectual property review.

The Scientific umbrella distribution is built after the complete Cluster
wheel matrix passes. It depends on the 1.x Landscape and Cluster releases
and forwards the optional `cuda12` extra. It contains no numerical code.
Verify a joint installation with the published Landscape 1.0.0 wheel and
the new Cluster 1.0.0 wheel. Publish Cluster before the umbrella package.

See the [repository release policy](../../RELEASING.md) for audited
build records and PyPI publication. The Scientific 1.0.0 description above
refers to that historical umbrella release; Scientific 1.1.0 also includes Assign.
