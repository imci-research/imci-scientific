# Software releases

PyPI is the distribution channel for IMCI Scientific and its constituent
libraries. GitHub hosts the source, documentation, tests, benchmarks,
version tags, and release checksum manifests. GitHub Release attachments
are not required for publication. Zenodo archives and version DOIs are
maintained for scientific citation when available.

## Release records

| Distribution | Version | Audited build | Source reference |
| --- | --- | --- | --- |
| imci-landscape | 1.0.0 | [46767621619](https://github.com/imci-research/imci-scientific/actions/runs/46767621619) | `landscape-v1.0.0` (same tree as build commit `a907cc5`) |
| imci-cluster | 1.0.0 | [46988917631](https://github.com/imci-research/imci-scientific/actions/runs/46988917631), attempt 2 | `1fcd522581c1fe5ca754a471915db1b8fef27294` |
| imci-scientific | 1.0.0 | [46988917631](https://github.com/imci-research/imci-scientific/actions/runs/46988917631), attempt 2 | `1fcd522581c1fe5ca754a471915db1b8fef27294` |
| imci-assign | 1.0.0 | [47426208606](https://github.com/imci-research/imci-scientific/actions/runs/47426208606) | `82b508f934f313197c73693ce0d6a1da987d338c` |
| imci-scientific | 1.1.0 | [47426208606](https://github.com/imci-research/imci-scientific/actions/runs/47426208606) | `82b508f934f313197c73693ce0d6a1da987d338c` |

This table identifies audited builds, not confirmation of publication.
The version-specific manifests are under
[.github/release-manifests](.github/release-manifests/). Do not alter a
manifest to accommodate a different build of the same version.

## Publication procedure

1. Build on a clean revision and complete the package's numerical,
   hardware, licensing, installation and distribution checks.
2. Review the build outputs, record the exact artifact inventory and
   SHA-256 hashes, and retain the successful run ID, source SHA and
   run attempt. Create a version tag identifying the audited source
   revision. For distinct packages use package-qualified tags.
3. Configure the package-specific PyPI Trusted Publisher. Manually run
   the publishing workflow on main. The workflow downloads the audited
   Actions artifacts, verifies the inventory and hashes, checks package
   metadata, and uploads without rebuilding. Publish dependencies
   before the umbrella package.
4. Verify the complete non-yanked PyPI inventory and SHA-256 hashes
   against the manifest, and test installation in a clean environment.
   Record changes in the package changelog and citation metadata.
5. Remove redundant GitHub Release binary assets only after that
   version's PyPI inventory matches and any scientific archive links
   have been reviewed. Preserve tags, source history, checksums and
   citation metadata.

Actions artifacts have finite retention. If audited files expire before
publication, recover the exact files from a verified archive or prepare
and audit a new release. Do not silently substitute newly rebuilt files.
The [Audit PyPI distributions](https://github.com/imci-research/imci-scientific/actions/workflows/audit-pypi.yml)
workflow checks the published inventories independently; a missing or
incomplete PyPI release fails its corresponding check.

## Version history

- [Landscape](imci-landscape/CHANGELOG.md)
- [Cluster](imci-cluster/CHANGELOG.md)
- [Assign](imci-assign/CHANGELOG.md)
- [Scientific umbrella distribution](CHANGELOG.md)
