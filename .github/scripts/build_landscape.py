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
    run(sys.executable, "-m", "pytest", "-q", "-rs", f"--junitxml={filename}")
    suites = list(ET.parse(filename).iter("testsuite"))
    assert sum(int(s.get("tests", 0)) for s in suites) == 158
    assert all(int(s.get("skipped", 0)) == 0 for s in suites)


def inspect_wheel(wheel):
    name, version, _, tags = parse_wheel_filename(wheel.name)
    assert name == "imci-landscape" and str(version) == VERSION
    assert tags.intersection(sys_tags()), f"Incompatible wheel: {wheel.name}"
    expected = {
        "linux-x86_64": "manylinux_2_28_x86_64",
        "linux-aarch64": "manylinux_2_28_aarch64",
        "macos-arm64": "arm64",
        "macos-x86_64": "x86_64",
        "windows-amd64": "win_amd64",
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
        assert binaries[0].startswith("imci/landscape/_native.")
        with tempfile.TemporaryDirectory() as tmp:
            native = Path(tmp) / Path(binaries[0]).name
            native.write_bytes(archive.read(binaries[0]))
            if TARGET.startswith("linux"):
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
                n for n in names if n.endswith("/imci-landscape/" + filename)
            )
            assert archive.extractfile(member).read() == Path(filename).read_bytes()
        for crate in ("imci-core", "imci-landscape"):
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
    args = [
        "maturin", "build", "--release", "--locked", "--interpreter",
        sys.executable, "--out", str(DIST),
    ]
    if TARGET.startswith("linux"):
        args += ["--compatibility", "manylinux_2_28", "--auditwheel", "check"]
    else:
        args += ["--compatibility", "pypi"]
    if TARGET == "linux-x86_64" and sys.version_info[:2] == (3, 13):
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
        "import imci.landscape._native; from importlib.metadata import version; "
        "assert version('imci-landscape') == '1.0.0'",
    )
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
