"""Build and verify a release distribution on its target platform."""

import email
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

DIST = Path("dist")
LICENSES = ("LICENSE", "THIRD_PARTY_NOTICES.txt", "RUST_STANDARD_LIBRARY_NOTICES.html")
TARGET = os.environ["RELEASE_TARGET"]


def run(*args):
    subprocess.run(args, check=True)


def validate_tests(filename):
    run(sys.executable, "-m", "pytest", "-q", "-rs", f"--junitxml={filename}")
    suites = list(ET.parse(filename).iter("testsuite"))
    assert sum(int(s.get("tests", 0)) for s in suites) == 503
    assert sum(int(s.get("skipped", 0)) for s in suites) == 84
    assert all(int(s.get("failures", 0))+int(s.get("errors", 0)) == 0 for s in suites)


def inspect(wheel):
    name, version, _, tags = parse_wheel_filename(wheel.name)
    assert name == "imci-assign" and str(version) == "1.0.0"
    assert tags.intersection(sys_tags())
    expected = {"linux-x86_64": "manylinux_2_28_x86_64",
                "linux-aarch64": "manylinux_2_28_aarch64",
                "macos-arm64": "arm64", "macos-x86_64": "x86_64",
                "windows-amd64": "win_amd64"}[TARGET]
    if TARGET.startswith("macos"):
        assert any(t.platform.startswith("macosx_") and t.platform.endswith("_"+expected) for t in tags)
    else:
        assert any(t.platform == expected for t in tags)
    with ZipFile(wheel) as z:
        names = z.namelist()
        meta = email.message_from_bytes(z.read(next(n for n in names if n.endswith(".dist-info/METADATA"))))
        assert meta["License-Expression"] == "LicenseRef-BNA-1.0"
        assert meta["Version"] == "1.0.0"
        for filename in LICENSES:
            member = next(n for n in names if n.endswith(".dist-info/licenses/"+filename))
            assert z.read(member) == Path(filename).read_bytes()
        for source in Path("python/imci/assign").glob("*.py"):
            assert z.read("imci/assign/"+source.name) == source.read_bytes()
        assert not any(n.startswith(("imci/cluster/", "imci/landscape/")) for n in names)
        native = [n for n in names if n.lower().endswith((".so", ".pyd", ".dll", ".dylib")) or ".so." in Path(n).name]
        assert len(native) == 1 and native[0].startswith("imci/assign/_native.")
        (DIST/"wheel-inventory.txt").write_text("\n".join(names)+"\n", encoding="utf-8")
    if TARGET.startswith("linux"):
        run("auditwheel", "show", str(wheel))


def main():
    assert ".".join(map(str, sys.version_info[:2])) == os.environ["PYTHON_VERSION"]
    rust = subprocess.check_output(["rustc", "--version"], text=True).strip()
    assert rust.startswith("rustc 1.100.1 ")
    root = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    shutil.copyfile(root/"share/doc/rust/COPYRIGHT-library.html", LICENSES[2])
    DIST.mkdir(exist_ok=True)
    args = ["maturin", "build", "--release", "--locked", "--interpreter", sys.executable,
            "--out", str(DIST)]
    if TARGET.startswith("linux"):
        args += ["--compatibility", "manylinux_2_28", "--auditwheel", "check"]
    else:
        args += ["--compatibility", "pypi"]
    if TARGET == "linux-x86_64" and sys.version_info[:2] == (3, 13):
        args.append("--sdist")
    run(*args)
    wheel, = DIST.glob("*.whl")
    inspect(wheel)
    run(sys.executable, "-m", "twine", "check", "--strict", str(wheel))
    run(sys.executable, "-m", "pip", "install", "--no-deps", str(wheel))
    run(sys.executable, "-c", "from importlib.metadata import version; import sys; from imci.assign import solve_sparse; assert version('imci-assign') == '1.0.0'; assert 'cupy' not in sys.modules; assert solve_sparse([0,2,4],[0,1,0,1],[4.,0.,0.,4.],[0,1],[1,1],[1,1],2).objective==0")
    validate_tests(DIST/"test-results.xml")
    for sdist in DIST.glob("*.tar.gz"):
        with tarfile.open(sdist) as t:
            names = t.getnames()
            for filename in (*LICENSES, "Cargo.lock"):
                member = next(n for n in names if n.count("/") == 1 and n.endswith("/"+filename))
                assert t.extractfile(member).read() == Path(filename).read_bytes()
            assert not any(n.endswith(".zip") or "assign-release-cuda/" in n for n in names)
            (DIST/"sdist-inventory.txt").write_text("\n".join(names)+"\n", encoding="utf-8")
        run(sys.executable, "-m", "twine", "check", "--strict", str(sdist))
        os.environ["MATURIN_PEP517_ARGS"] = "--locked"
        run(sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "--force-reinstall", str(sdist))
        validate_tests(DIST/"test-results-sdist.xml")
    report = [rust, sys.version, platform.platform()]
    report.extend(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
                  for p in sorted(DIST.iterdir()) if p.name.endswith((".whl", ".tar.gz")))
    (DIST/"build-report.txt").write_text("\n".join(report)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
