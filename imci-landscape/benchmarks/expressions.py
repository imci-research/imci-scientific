"""Native expression derivatives and stationary-point recovery."""

import argparse
import json
import math
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from imci.landscape import Expression, Polynomial, critical_points
from cases import diagnostics


def cases():
    a = math.sqrt(math.log(2.0))

    def gaussian(x, shear=False):
        u, v = x
        e = np.exp(-u * u)
        t = v - np.sin(u) if shear else v
        d = np.cos(u) if shear else 0.0
        dd = -np.sin(u) if shear else 0.0
        f = u * u + 2 * e + t * t
        g = np.array([2 * u - 4 * u * e - 2 * t * d, 2 * t])
        h = np.array(
            [
                [2 - 4 * e + 8 * u * u * e + 2 * d * d - 2 * t * dd, -2 * d],
                [-2 * d, 2.0],
            ]
        )
        return f, g, h

    for shear in (False, True):
        roots = np.array([[-a, 0.0], [0.0, 0.0], [a, 0.0]])
        if shear:
            roots[:, 1] = np.sin(roots[:, 0])
        yield (
            "gaussian_shear" if shear else "gaussian_wells",
            "x*x+2*exp(-x*x)+(y-sin(x))**2" if shear else "x*x+2*exp(-x*x)+y*y",
            roots,
            lambda x, shear=shear: gaussian(x, shear),
            None,
        )

    def logarithmic(x):
        u, v = x
        return (
            np.log1p(u * u) + v * v,
            np.array([2 * u / (1 + u * u), 2 * v]),
            np.diag([2 * (1 - u * u) / (1 + u * u) ** 2, 2.0]),
        )

    yield "logarithmic", "log(1+x*x)+y*y", np.zeros((1, 2)), logarithmic, None

    def quartic(x):
        u, v = x
        return (
            u**4 - 2 * u * u + v * v,
            np.array([4 * u**3 - 4 * u, 2 * v]),
            np.diag([12 * u * u - 4, 2.0]),
        )

    yield (
        "quartic",
        "x**4-2*x*x+y*y",
        np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]),
        quartic,
        {(4, 0): 1.0, (2, 0): -2.0, (0, 2): 1.0},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="expression_results.json")
    args = parser.parse_args()
    if args.starts < 1 or args.repeats < 1:
        parser.error("starts and repeats must be positive")
    data = dict(
        imci_version=version("imci-landscape"),
        platform=platform.platform(),
        numpy=np.__version__,
        python=platform.python_version(),
        starts=args.starts,
        seeds=args.seeds,
        workers=args.workers,
        repeats=args.repeats,
        rows=[],
    )
    for name, source, roots, oracle, terms in cases():
        for scale in (1e-12, 1.0, 1e12):
            model = Expression(f"{scale}*({source})", ["x", "y"], scale=scale)
            for seed in args.seeds:
                starts = np.random.default_rng(seed).uniform(-2, 2, (args.starts, 2))
                errors = []
                for x in starts[: min(64, len(starts))]:
                    actual = model.evaluate(x)
                    expected = oracle(x)
                    errors.append(
                        [
                            float(np.max(np.abs(np.asarray(a) / scale - np.asarray(b))))
                            for a, b in zip(actual, expected)
                        ]
                    )
                models = [("expression", model)]
                if terms is not None and scale == 1.0:
                    models.append(("polynomial", Polynomial.from_terms(terms)))
                for label, p in models:
                    opts = dict(
                        x_tol=1e-8,
                        grad_tol=1e-10,
                        workers=args.workers,
                        tolerance_mode="normalized"
                        if label == "expression"
                        else "absolute",
                    )
                    result = critical_points(p, starts, **opts)
                    seconds = []
                    for _ in range(args.repeats):
                        t = time.perf_counter()
                        other = critical_points(p, starts, **opts)
                        seconds.append(time.perf_counter() - t)
                        if other != result:
                            raise RuntimeError("non-deterministic result")
                    c = dict(exact=roots, gh=lambda x: oracle(x)[1:])
                    diag = diagnostics(
                        c,
                        [(q.x, q.kind, q.hits) for q in result.points],
                        1e-10 * (1 + 1e-5),
                    )
                    data["rows"].append(
                        dict(
                            case=name,
                            representation=label,
                            scale=scale,
                            seed=seed,
                            seconds=seconds,
                            median_seconds=statistics.median(seconds),
                            statuses=result.statuses,
                            representatives=diag,
                            derivative_max_abs_error=np.max(errors, axis=0).tolist()
                            if label == "expression"
                            else None,
                            hit_accounting=sum(q.hits for q in result.points)
                            == result.statuses.get("converged", 0),
                            budget_accounting=sum(result.statuses.values())
                            == args.starts,
                        )
                    )
            Path(args.output).write_text(json.dumps(data, indent=2) + "\n")
            print(name, scale, flush=True)


if __name__ == "__main__":
    main()
