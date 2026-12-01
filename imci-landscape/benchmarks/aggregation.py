"""Python and native aggregation with a common local solver."""

import argparse
from importlib.metadata import version
import json
import statistics
import time
import platform
import sys
import numpy as np
from imci.landscape import Polynomial, critical_points, _native
from imci.landscape.api import _aggregate_raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 8, 16, 24, 0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", default="aggregation_results.json")
    args = parser.parse_args()
    if (
        args.repeats < 1
        or min(args.starts) < 1
        or min(args.workers) < 0
        or max(args.workers) > 256
    ):
        parser.error("positive repeats and starts, workers 0..256 required")
    p = Polynomial.from_terms({(4, 0): 1, (2, 0): -2, (0, 4): 1, (0, 2): -2})
    out = {
        "version": version("imci-landscape"),
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "seed": 42,
        "rows": [],
    }
    for n in args.starts:
        x = np.random.default_rng(42).uniform(-2, 2, (n, 2))
        for workers in args.workers:
            params = (
                p._coefficients,
                p._exponents,
                x,
                1e-10,
                1e-7,
                1e-10,
                100,
                workers,
            )

            def raw():
                return _native.search(*params)

            def legacy():
                # Reproduce public API validation of the benchmark input.
                data = np.asarray(x, dtype=np.float64, order="C")
                if (
                    data.ndim != 2
                    or data.shape[1] != p.dimension
                    or not np.isfinite(data).all()
                ):
                    raise ValueError("invalid starts")
                return _aggregate_raw(raw(), len(data), 1e-5, "rust")

            def current():
                return critical_points(p, x, workers=workers, tolerance_mode="absolute")

            methods = {"raw": raw, "legacy": legacy, "current": current}
            assert legacy() == current(), "aggregation parity failed"
            result = current()
            assert sum(result.statuses.values()) == n
            assert sum(q.hits for q in result.points) == result.statuses.get(
                "converged", 0
            )
            expected = {(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)}
            found = sum(
                any(
                    np.linalg.norm(np.subtract(q.x, root)) < 1e-5 for q in result.points
                )
                for root in expected
            )
            timings = {key: [] for key in methods}
            for i in range(args.repeats):
                # Rotate order to reduce systematic warm-up/thermal bias.
                keys = list(methods)
                keys = keys[i % len(keys) :] + keys[: i % len(keys)]
                for key in keys:
                    t = time.perf_counter()
                    value = methods[key]()
                    timings[key].append(time.perf_counter() - t)
                    del value
            medians = {k: statistics.median(v) for k, v in timings.items()}
            row = {
                "starts": n,
                "workers": workers,
                "seconds": timings,
                "median_seconds": medians,
                "legacy_over_current": medians["legacy"] / medians["current"],
                "known_roots_found": found,
                "unique_points": len(result.points),
                "classification": {
                    "minima": len(result.minima),
                    "maxima": len(result.maxima),
                    "saddles": len(result.saddles),
                    "degenerate": len(result.degenerate),
                },
                "statuses": result.statuses,
                "parity": True,
                "max_gradient_residual": max(
                    (q.residual for q in result.points), default=None
                ),
            }
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
