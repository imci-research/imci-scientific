"""Build and validate a release artifact on its target platform."""

import email
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

DIST = Path("dist")
LICENSES = (
    "LICENSE",
    "THIRD_PARTY_NOTICES.txt",
    "RUST_STANDARD_LIBRARY_NOTICES.html",
)
TARGET = os.environ["RELEASE_TARGET"]
VERSION = "1.0.0"


def run(*args):
    subprocess.run(args, check=True)


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def tests(filename):
    run(sys.executable, "-m", "pytest", "-q", "-rs", "-k", "not test_gpu_", f"--junitxml={filename}")
    suites = list(ET.parse(filename).iter("testsuite"))
    assert sum(int(s.get("tests", 0)) for s in suites) == 96
    assert all(int(s.get("skipped", 0)) == 0 for s in suites)


def inspect_wheel(wheel):
    name, version, _, tags = parse_wheel_filename(wheel.name)
    assert name == "imci-cluster" and str(version) == VERSION
    assert tags.intersection(sys_tags()), f"Incompatible wheel: {wheel.name}"
    expected = {
        "linux-x86_64": "manylinux_2_28_x86_64",
        "linux-aarch64": "manylinux_2_28_aarch64",
        "macos-arm64": "arm64",
        "macos-x86_64": "x86_64",
        "windows-amd64": "win_amd64",
        "local-linux-x86_64": "linux_x86_64",
    }[TARGET]
    if TARGET.startswith("macos"):
        assert any(
            t.platform.startswith("macosx_") and t.platform.endswith("_" + expected)
            for t in tags
        )
    else:
        assert any(t.platform == expected for t in tags)

    with ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata = email.message_from_bytes(
            archive.read(next(n for n in names if n.endswith(".dist-info/METADATA")))
        )
        assert metadata["License-Expression"] == "LicenseRef-BNA-1.0"
        assert SpecifierSet(metadata["Requires-Python"]) == SpecifierSet(">=3.10,<3.14")
        requirements = [Requirement(r) for r in metadata.get_all("Requires-Dist", [])]
        assert {r.name for r in requirements if r.marker is None} == {"numpy"}
        cuda = [r for r in requirements if r.name == "cupy-cuda12x"]
        assert len(cuda) == 1 and cuda[0].marker is not None
        marker = cuda[0].marker
        for system, machine, expected_cuda in (
            ("linux", "x86_64", True), ("linux", "aarch64", True),
            ("win32", "AMD64", True), ("darwin", "arm64", False),
            ("win32", "ARM64", False),
        ):
            assert marker.evaluate({"sys_platform": system, "platform_machine": machine,
                                    "extra": "cuda12"}) == expected_cuda
        assert not marker.evaluate({"sys_platform": "linux", "platform_machine": "x86_64",
                                    "extra": ""})
        for path in ("api.py", "bandwidth.py", "_cuda.py", "_qc.cu", "_calibration.py", "calibrate.py", "__init__.py"):
            assert f"imci/cluster/{path}" in names
            assert archive.read(f"imci/cluster/{path}") == Path("python/imci/cluster", path).read_bytes()
        assert not any(n.startswith("imci/landscape/") for n in names)
        assert any(".dist-info/sboms/" in n and n.endswith(".json") for n in names)
        assert not any("dqc" in n.lower() or "pydqm" in n.lower() for n in names)
        (DIST / "wheel-metadata.txt").write_bytes(archive.read(next(n for n in names if n.endswith(".dist-info/METADATA"))))
        (DIST / "wheel-inventory.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        for filename in LICENSES:
            member = next(
                n for n in names if n.endswith(".dist-info/licenses/" + filename)
            )
            assert archive.read(member) == Path(filename).read_bytes()
        binaries = [
            n
            for n in names
            if n.lower().endswith((".so", ".pyd", ".dll", ".dylib"))
            or ".so." in Path(n).name
        ]
        assert len(binaries) == 1, f"Unexpected bundled libraries: {binaries}"
        assert binaries[0].startswith("imci/cluster/_native.")
        with tempfile.TemporaryDirectory() as tmp:
            native = Path(tmp) / Path(binaries[0]).name
            native.write_bytes(archive.read(binaries[0]))
            if TARGET.startswith("linux") or TARGET == "local-linux-x86_64":
                return (
                    output("readelf", "-d", str(native))
                    + "\n\n"
                    + output("auditwheel", "show", str(wheel))
                )
            if TARGET.startswith("macos"):
                return output("otool", "-L", str(native)) + "\n\n" + output(
                    "otool", "-l", str(native)
                )
            import pefile

            pe = pefile.PE(str(native))
            imports = []
            for directory in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
                imports.extend(
                    entry.dll.decode("ascii") for entry in getattr(pe, directory, [])
                )
            pe.close()
            return "\n".join(sorted(set(imports), key=str.lower))


def inspect_sdist(sdist):
    with tarfile.open(sdist) as archive:
        names = archive.getnames()
        for filename in LICENSES:
            member = next(
                n for n in names if n.endswith("/imci-cluster/" + filename)
            )
            assert archive.extractfile(member).read() == Path(filename).read_bytes()
        assert not any("dqc" in n.lower() or "pydqm" in n.lower() for n in names)
        for path in ("api.py", "bandwidth.py", "_cuda.py", "_qc.cu", "_calibration.py", "calibrate.py", "__init__.py"):
            member = next(n for n in names if n.endswith("/python/imci/cluster/" + path))
            assert archive.extractfile(member).read() == Path("python/imci/cluster", path).read_bytes()
        assert not any("/benchmarks/results/" in n and n.endswith(".json") for n in names)
        (DIST / "sdist-inventory.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        for crate in ("imci-core", "imci-cluster"):
            assert any(n.endswith(f"/crates/{crate}/Cargo.toml") for n in names)
        lock = next(n for n in names if n.endswith("/Cargo.lock"))
        assert archive.extractfile(lock).read() == Path("../Cargo.lock").read_bytes()


def main():
    assert ".".join(map(str, sys.version_info[:2])) == os.environ["PYTHON_VERSION"]
    toolchain = output("rustc", "--version", "--verbose")
    assert toolchain.startswith("rustc 1.100.1 ")
    sysroot = Path(output("rustc", "--print", "sysroot"))
    shutil.copyfile(sysroot / "share/doc/rust/COPYRIGHT-library.html", LICENSES[2])
    DIST.mkdir(exist_ok=True)
    run("cargo", "test", "--locked", "-p", "imci-core", "-p", "imci-landscape", "-p", "imci-cluster")
    args = [
        "maturin", "build", "--release", "--locked", "--interpreter",
        sys.executable, "--out", str(DIST),
    ]
    if TARGET == "local-linux-x86_64":
        args += ["--compatibility", "linux"]
    elif TARGET.startswith("linux"):
        args += ["--compatibility", "manylinux_2_28", "--auditwheel", "check"]
    else:
        args += ["--compatibility", "pypi"]
    if TARGET in ("linux-x86_64", "local-linux-x86_64") and sys.version_info[:2] == (3, 13):
        args.append("--sdist")
    run(*args)
    wheel, = DIST.glob("*.whl")
    linkage = inspect_wheel(wheel)
    report = [
        toolchain, sys.version, platform.platform(), wheel.name,
        hashlib.sha256(wheel.read_bytes()).hexdigest(), linkage,
    ]
    run(sys.executable, "-m", "twine", "check", "--strict", str(wheel))
    run(sys.executable, "-m", "pip", "install", "--no-deps", str(wheel))
    run(
        sys.executable, "-c",
        "import imci.cluster._native; from importlib.metadata import version; "
        "assert version('imci-cluster') == '1.0.0'",
    )
    run(sys.executable, "-c", "import importlib.util, sys; "
        "assert importlib.util.find_spec('cupy') is None; "
        "from imci.cluster import QuantumClustering, scan_bandwidths; "
        "assert QuantumClustering(1.).fit_predict([[0.],[0.]]).tolist() == [0,0]; "
        "assert len(scan_bandwidths([[0.],[0.]],[0.5,1.]).partitions) == 2; "
        "assert 'cupy' not in sys.modules and 'sklearn' not in sys.modules")
    tests(DIST / "test-results.xml")
    for sdist in DIST.glob("*.tar.gz"):
        inspect_sdist(sdist)
        run(sys.executable, "-m", "twine", "check", "--strict", str(sdist))
        os.environ["MATURIN_PEP517_ARGS"] = "--locked"
        run(
            sys.executable, "-m", "pip", "install", "--force-reinstall",
            "--no-deps", "--no-build-isolation", str(sdist),
        )
        tests(DIST / "test-results-sdist.xml")
        report.extend([sdist.name, hashlib.sha256(sdist.read_bytes()).hexdigest()])
    (DIST / "build-report.txt").write_text("\n\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
