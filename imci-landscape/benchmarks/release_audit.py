"""High-precision quantum derivatives and multistart coverage."""

import argparse
from decimal import Decimal, localcontext
from importlib.metadata import version
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np

from imci.landscape import QuantumPotential, critical_points, discover_critical_points
from quantum import product_case, independent_audit, quotient_oracle


def decimal_oracle(centers, sigma, x):
    with localcontext() as ctx:
        ctx.prec = 80
        D = lambda v: Decimal.from_float(float(v))
        s = D(sigma)
        n = len(x)
        t = [[(D(a) - D(b)) / s for a, b in zip(x, c)] for c in centers]
        u = [sum(v * v for v in row) / 2 for row in t]
        w = [(min(u) - v).exp() for v in u]
        g = [[v / s for v in row] for row in t]
        den = sum(w)
        f = sum(a * b for a, b in zip(w, u)) / den
        dd = [-sum(w[k] * g[k][i] for k in range(len(u))) for i in range(n)]
        grad = [
            sum(w[k] * (1 - u[k]) * g[k][i] for k in range(len(u))) / den
            - f * dd[i] / den
            for i in range(n)
        ]
        h = [[Decimal(0) for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                eye = Decimal(int(i == j)) / s**2
                d2 = sum(w[k] * (g[k][i] * g[k][j] - eye) for k in range(len(u)))
                d2num = sum(
                    w[k] * ((u[k] - 2) * g[k][i] * g[k][j] + (1 - u[k]) * eye)
                    for k in range(len(u))
                )
                h[i][j] = (d2num - f * d2 - grad[i] * dd[j] - dd[i] * grad[j]) / den
        return float(f), np.array(grad, dtype=float), np.array(h, dtype=float)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    p.add_argument("--budgets", type=int, nargs="+", default=[512, 2000, 8000])
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", default="release_audit.json")
    args = p.parse_args()
    if min(args.budgets + [args.repeats]) < 1:
        p.error("positive budgets and repeats required")
    out = dict(
        version=version("imci-landscape"),
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        settings=vars(args),
        derivatives=[],
        coverage=[],
    )

    def save():
        Path(args.output).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")

    rng = np.random.default_rng(907)
    cases = [
        ("pair", *product_case(2, 1, 1.0)),
        ("rotated_pair", *product_case(8, 1, 1.0, rotate=True)),
        ("product4", *product_case(4, 4, 1.0, rotate=True)),
    ]
    for name, c, s, exact in cases:
        model = QuantumPotential(c, s)
        probes = [
            (f"random_{i}", x)
            for i, x in enumerate(rng.uniform(-3, 3, (16, c.shape[1])))
        ]
        probes += [("far50", np.full(c.shape[1], 50.0))]
        if name == "pair":
            probes += [
                (f"transverse_{y:g}", np.array([0.3, y])) for y in [1e6, 1e8, -1e8]
            ]
        for label, x in probes:
            want = decimal_oracle(c, s, x)
            row = dict(case=name, probe=label, x=x.tolist())
            try:
                got = model.evaluate(x)
                row["max_abs_error"] = [
                    float(np.max(np.abs(np.asarray(a) - b))) for a, b in zip(got, want)
                ]
                row["max_scaled_error"] = [
                    float(
                        np.max(np.abs(np.asarray(a) - b) / np.maximum(1.0, np.abs(b)))
                    )
                    for a, b in zip(got, want)
                ]
                row["finite"] = True
            except FloatingPointError:
                row["finite"] = False
            out["derivatives"].append(row)
        save()
    name, c, s, exact = cases[-1]
    model = QuantumPotential(c, s)
    oracle = lambda x: quotient_oracle(c, s, x)
    for budget in args.budgets:
        for seed in args.seeds:
            starts = np.random.default_rng(seed).uniform(-3, 3, (budget, 4))
            opts = dict(x_tol=1e-8, grad_tol=1e-10, workers=args.workers)
            jobs = {
                "uniform": lambda: critical_points(model, starts, **opts),
                "adaptive": lambda: discover_critical_points(
                    model, [[-3, 3]] * 4, budget=budget, seed=seed, **opts
                ),
            }
            order = list(jobs) if seed % 2 == 0 else list(reversed(jobs))
            for strategy in order:
                f = jobs[strategy]
                result = f()
                times = []
                for _ in range(args.repeats):
                    t = time.perf_counter()
                    other = f()
                    times.append(time.perf_counter() - t)
                    if other != result:
                        raise RuntimeError("non-deterministic result")
                out["coverage"].append(
                    dict(
                        budget=budget,
                        seed=seed,
                        strategy=strategy,
                        statuses=result.statuses,
                        median_seconds=statistics.median(times),
                        seconds=times,
                        representatives=independent_audit(result, oracle, exact),
                        hit_accounting=sum(q.hits for q in result.points)
                        == result.statuses.get("converged", 0),
                        budget_accounting=sum(result.statuses.values()) == budget,
                    )
                )
            save()
            print(budget, seed, flush=True)


if __name__ == "__main__":
    main()
