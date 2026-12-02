"""Verify the dependency-only distribution and the complete Cluster wheel set."""

import argparse
import email
import tarfile
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import parse_sdist_filename, parse_wheel_filename


def verify_metadata(raw):
    metadata = email.message_from_bytes(raw)
    assert metadata["Name"] == "imci-scientific"
    assert metadata["Version"] == "1.0.0"
    assert metadata["License-Expression"] == "LicenseRef-BNA-1.0"
    assert SpecifierSet(metadata["Requires-Python"]) == SpecifierSet(">=3.10,<3.14")
    requirements = [Requirement(r) for r in metadata.get_all("Requires-Dist", [])]
    base = [r for r in requirements if r.marker is None]
    assert {r.name for r in base} == {"imci-cluster", "imci-landscape"}
    assert len(base) == 2 and all(r.specifier == SpecifierSet(">=1.0,<2") for r in base)
    extra, = [r for r in requirements if r.marker is not None]
    assert extra.name == "imci-cluster" and extra.extras == {"cuda12"}
    assert extra.specifier == SpecifierSet(">=1.0,<2")
    assert extra.marker.evaluate({"extra": "cuda12"})
    assert not extra.marker.evaluate({"extra": ""})


def verify_umbrella(dist):
    wheel, = dist.glob("imci_scientific-*.whl")
    sdist, = dist.glob("imci_scientific-*.tar.gz")
    name, version, _, tags = parse_wheel_filename(wheel.name)
    assert name == "imci-scientific" and str(version) == "1.0.0"
    assert {str(tag) for tag in tags} == {"py3-none-any"}
    license_bytes = Path("LICENSE").read_bytes()
    with ZipFile(wheel) as archive:
        names = archive.namelist()
        assert all(n.split("/", 1)[0].endswith(".dist-info") for n in names)
        verify_metadata(archive.read(next(n for n in names if n.endswith("/METADATA"))))
        assert archive.read(next(n for n in names if n.endswith("/licenses/LICENSE"))) == license_bytes
    name, version = parse_sdist_filename(sdist.name)
    assert name == "imci-scientific" and str(version) == "1.0.0"
    with tarfile.open(sdist) as archive:
        files = [m for m in archive.getmembers() if m.isfile()]
        for member in files:
            path = Path(member.name).parts[1:]
            assert path[0] in {"LICENSE", "MANIFEST.in", "README.md", "pyproject.toml", "PKG-INFO", "setup.cfg", "imci_scientific.egg-info"}, member.name
        verify_metadata(archive.extractfile(next(m for m in files if m.name.count("/") == 1 and m.name.endswith("/PKG-INFO"))).read())
        assert archive.extractfile(next(m for m in files if m.name.endswith("/LICENSE"))).read() == license_bytes
    print("Scientific wheel and source distribution verified")


def verify_cluster(artifacts):
    wheels = list(artifacts.rglob("imci_cluster-*.whl"))
    sdists = list(artifacts.rglob("imci_cluster-*.tar.gz"))
    assert len(wheels) == 20 and len(sdists) == 1
    assert len({w.name for w in wheels}) == 20
    name, version = parse_sdist_filename(sdists[0].name)
    assert name == "imci-cluster" and str(version) == "1.0.0"
    seen = set()
    for wheel in wheels:
        name, version, _, tags = parse_wheel_filename(wheel.name)
        assert name == "imci-cluster" and str(version) == "1.0.0"
        targets = set()
        for tag in tags:
            assert tag.interpreter in {"cp310", "cp311", "cp312", "cp313"}
            assert tag.abi == tag.interpreter
            p = tag.platform
            if p in {"manylinux_2_28_x86_64", "manylinux_2_28_aarch64", "win_amd64"}:
                targets.add((tag.interpreter, p))
            elif p.startswith("macosx_"):
                for arch in ("arm64", "x86_64"):
                    if p.endswith("_" + arch):
                        targets.add((tag.interpreter, "macos_" + arch))
        assert len(targets) == 1, wheel.name
        assert not (seen & targets), wheel.name
        seen.update(targets)
    assert len(seen) == 20
    print("All 20 Cluster wheel targets and one source distribution verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--cluster-artifacts", type=Path)
    args = parser.parse_args()
    verify_umbrella(args.dist)
    if args.cluster_artifacts is not None:
        verify_cluster(args.cluster_artifacts)
