"""Compare non-yanked PyPI distributions with reviewed SHA-256 manifests."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


def check(project, version, manifest):
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, filename = line.split()
        if filename in expected:
            raise ValueError(f"Duplicate manifest entry: {filename}")
        expected[filename] = digest
    if not expected:
        raise ValueError("Empty manifest")
    try:
        with urlopen(f"https://pypi.org/pypi/{project}/{version}/json", timeout=30) as response:
            release = json.load(response)
    except HTTPError as exc:
        print(f"{project} {version}: PyPI returned HTTP {exc.code}")
        return False
    except URLError as exc:
        print(f"{project} {version}: PyPI unavailable: {exc.reason}")
        return False
    actual = {f["filename"]: f["digests"]["sha256"] for f in release["urls"] if not f["yanked"]}
    missing = expected.keys() - actual.keys()
    unexpected = actual.keys() - expected.keys()
    mismatched = {name for name in expected.keys() & actual.keys() if expected[name] != actual[name]}
    print(f"{project} {version}: {len(actual)} non-yanked files, {len(expected)} expected")
    for label, names in (("Missing", missing), ("Unexpected", unexpected), ("Digest mismatch", mismatched)):
        for name in sorted(names):
            print(f"  {label}: {name}")
    if actual == expected:
        print("  Verified complete inventory and SHA-256 hashes")
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("version")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if check(args.project, args.version, args.manifest) else 1)


if __name__ == "__main__":
    main()
