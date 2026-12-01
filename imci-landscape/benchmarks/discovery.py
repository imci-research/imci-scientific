"""Root coverage at fixed local-solve budgets."""

import argparse
import json
import os
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from imci.landscape import Polynomial, critical_points, discover_critical_points
from cases import close_roots, coupled, shear, diagnostics


def asymmetric():
    roots = np.array([-0.0015, 0.0002, 0.001])
    s1 = roots.sum()
    s2 = roots[0] * roots[1] + roots[0] * roots[2] + roots[1] * roots[2]
    s3 = roots.prod()
    terms = {
        (4, 0): 1.0,
        (3, 0): -4 * s1 / 3,
        (2, 0): 2 * s2,
        (1, 0): -4 * s3,
        (0, 2): 1.0,
        (0, 1): -0.46,
        (0, 0): 0.23**2,
    }

    def gh(x):
        u, v = x
        return (
            np.array([4 * np.prod(u - roots), 2 * (v - 0.23)]),
            np.diag([4 * (3 * u * u - 2 * s1 * u + s2), 2.0]),
        )

    return dict(
        name="asymmetric_close_roots",
        terms=terms,
        exact=np.column_stack((roots, np.full(3, 0.23))),
        gh=gh,
        box=2.0,
    )


def latin_hypercube(n, dim, rng):
    return np.column_stack(
        [(rng.permutation(n) + rng.random(n)) / n for _ in range(dim)]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int, default=[32, 128, 512, 2000])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="discovery_results.json")
    args = parser.parse_args()
    if min(args.budgets) < 1 or args.repeats < 1:
        parser.error("budgets and repeats must be positive")
    cases = [
        close_roots(0.001),
        asymmetric(),
        coupled(1.0),
        coupled(1.9999),
        coupled(2.0001),
        shear(3.0),
    ]
    methods = ["uniform", "latin_hypercube", "adaptive"]
    options = dict(
        grad_tol=1e-10, x_tol=1e-8, max_iter=100, workers=args.workers, method="newton"
    )
    data = dict(
        imci_version=version("imci-landscape"),
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        cpu_count=os.cpu_count(),
        budgets=args.budgets,
        seeds=args.seeds,
        repeats=args.repeats,
        solver=options,
        rows=[],
    )
    output = Path(args.output)
    for c in cases:
        model = Polynomial.from_terms(c["terms"])
        bounds = np.tile([-c["box"], c["box"]], (model.dimension, 1))
        lower, upper = bounds.T
        scale = max(abs(v) for e, v in c["terms"].items() if any(e))
        oracle = dict(
            c, gh=lambda x, c=c, scale=scale: tuple(a / scale for a in c["gh"](x))
        )
        for budget in args.budgets:
            for i, seed in enumerate(args.seeds):

                def run(method):
                    if method == "adaptive":
                        return discover_critical_points(
                            model, bounds, budget=budget, seed=seed, **options
                        )
                    rng = np.random.default_rng(seed)
                    if method == "uniform":
                        starts = rng.uniform(lower, upper, (budget, model.dimension))
                    else:
                        starts = lower + (upper - lower) * latin_hypercube(
                            budget, model.dimension, rng
                        )
                    return critical_points(model, starts, **options)

                order = methods[i % 3 :] + methods[: i % 3]
                for method in order:
                    result = run(method)
                    seconds = []
                    for _ in range(args.repeats):
                        start = time.perf_counter()
                        other = run(method)
                        seconds.append(time.perf_counter() - start)
                        if other != result:
                            raise RuntimeError("non-deterministic search result")
                    diag = diagnostics(
                        oracle,
                        [(p.x, p.kind, p.hits) for p in result.points],
                        options["grad_tol"] * (1 + 1e-5),
                    )
                    data["rows"].append(
                        dict(
                            case=c["name"],
                            budget=budget,
                            seed=seed,
                            strategy=method,
                            seconds=seconds,
                            median_seconds=statistics.median(seconds),
                            statuses=result.statuses,
                            representatives=diag,
                            hit_accounting=sum(p.hits for p in result.points)
                            == result.statuses.get("converged", 0),
                            budget_accounting=sum(result.statuses.values())
                            == budget
                            == result.starts,
                        )
                    )
            output.write_text(json.dumps(data, indent=2) + "\n")
            print(c["name"], budget, flush=True)


if __name__ == "__main__":
    main()
