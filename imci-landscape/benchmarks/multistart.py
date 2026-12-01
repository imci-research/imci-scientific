"""Multistart benchmark against the SciPy reference backend."""

import argparse, json, platform, sys, time, statistics
from importlib.metadata import version
import numpy as np
import scipy
from imci.landscape import Polynomial, critical_points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--starts", type=int, nargs="+", default=[100, 1000, 10000])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--output", default="benchmark_results.json")
    a = parser.parse_args()
    if a.repeats < 1 or min(a.starts) < 1:
        parser.error("positive repeats and starts required")
    p = Polynomial.from_terms({(4, 0): 1, (2, 0): -2, (0, 4): 1, (0, 2): -2})
    out = {
        "imci_version": version("imci-landscape"),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "seed": 42,
        "expected_roots": 9,
        "rows": [],
    }
    for n in a.starts:
        x = np.random.default_rng(42).uniform(-2, 2, (n, 2))
        for backend, workers in [("reference", 1)] + (
            [] if a.reference_only else [("rust", w) for w in a.workers]
        ):
            critical_points(
                p,
                x[: min(10, n)],
                backend=backend,
                workers=workers,
                tolerance_mode="absolute",
            )
            durations = []
            for _ in range(a.repeats):
                t = time.perf_counter()
                r = critical_points(
                    p, x, backend=backend, workers=workers, tolerance_mode="absolute"
                )
                durations.append(time.perf_counter() - t)
            expected = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
            found = sum(
                any(np.linalg.norm(np.subtract(q.x, root)) < 1e-5 for q in r.points)
                for root in expected
            )
            row = dict(
                backend=backend,
                workers=workers,
                starts=n,
                seconds=durations,
                median_seconds=statistics.median(durations),
                unique_points=len(r.points),
                known_roots_found=found,
                classification={
                    "minima": len(r.minima),
                    "maxima": len(r.maxima),
                    "saddles": len(r.saddles),
                    "degenerate": len(r.degenerate),
                },
                statuses=r.statuses,
                max_gradient_residual=max((q.residual for q in r.points), default=None),
            )
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
    with open(a.output, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
