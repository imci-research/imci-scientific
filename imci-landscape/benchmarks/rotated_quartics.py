#!/usr/bin/env python3
"""Known-root validation and specialized baselines for rotated quartics.
SciPy and Numba use the separable representation; known roots are used
for validation only. Timings exclude JIT compilation.
"""

import argparse
from importlib.metadata import version
import itertools
import json
import math
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import root
from imci.landscape import Polynomial, critical_points

TOL = 1e-10
DEDUP = 1e-5
MAX_ITER = 100


def make_case(name, d, rotate=False, weights=None):
    rng = np.random.default_rng(2026 + d)
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0] if rotate else np.eye(d)
    w = np.ones(d) if weights is None else np.asarray(weights, dtype=float)
    terms = defaultdict(float)
    # Expand sum_i w_i [(Qx)_i^4 - 2 (Qx)_i^2] into sparse monomials.
    for i in range(d):
        for degree, scale in [(2, -2 * w[i]), (4, w[i])]:
            for inds in itertools.product(range(d), repeat=degree):
                exp = tuple(inds.count(j) for j in range(d))
                terms[exp] += scale * math.prod(Q[i, j] for j in inds)
    p = Polynomial.from_terms({k: v for k, v in terms.items() if v != 0})
    z = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=d)))
    exact = z @ Q
    kinds = [
        "minimum" if np.all(a != 0) else "maximum" if np.all(a == 0) else "saddle"
        for a in z
    ]
    return dict(name=name, d=d, Q=Q, w=w, p=p, exact=exact, kinds=kinds)


def aggregate(xs, residuals, Q, w):
    # Same residual-then-lexicographic greedy representative rule as IMCI.
    if len(xs) == 0:
        return []
    order = np.lexsort(
        tuple(xs[:, j] for j in reversed(range(xs.shape[1]))) + (residuals,)
    )
    xs, residuals = xs[order], residuals[order]
    remaining = np.ones(len(xs), dtype=bool)
    out = []
    for i in range(len(xs)):
        if not remaining[i]:
            continue
        ids = np.flatnonzero(remaining)
        near = np.linalg.norm(xs[ids] - xs[i], axis=1) <= DEDUP
        remaining[ids[near]] = False
        z = Q @ xs[i]
        eig = w * (12 * z * z - 4)
        cutoff = 1e-7 + 1e-10 * np.max(np.abs(eig))
        kind = (
            "degenerate"
            if np.any(np.abs(eig) <= cutoff)
            else "minimum"
            if np.all(eig > cutoff)
            else "maximum"
            if np.all(eig < -cutoff)
            else "saddle"
        )
        out.append((xs[i], kind, int(near.sum())))
    return out


def scipy_solve(c, starts):
    Q, w = c["Q"], c["w"]

    def grad(x):
        z = Q @ x
        return Q.T @ (4 * w * z * (z * z - 1))

    def hess(x):
        z = Q @ x
        return Q.T @ ((w * (12 * z * z - 4))[:, None] * Q)

    xs, rs = [], []
    for x in starts:
        with np.errstate(over="ignore", invalid="ignore"):
            r = root(
                grad,
                x,
                jac=hess,
                method="hybr",
                options={"maxfev": MAX_ITER * (c["d"] + 1), "xtol": 1e-12},
            )
            resid = float(np.linalg.norm(grad(r.x)))
        if np.isfinite(resid) and resid <= TOL and np.isfinite(r.x).all():
            xs.append(r.x)
            rs.append(resid)
    return aggregate(np.asarray(xs), np.asarray(rs), Q, w)


def make_numba():
    import numba
    from numba import njit, prange

    @njit(parallel=True)
    def solve(starts, Q, w):
        n, d = starts.shape
        result = np.empty_like(starts)
        residuals = np.full(n, np.inf)
        for i in prange(n):
            # Orthogonal change of coordinates: diagonal Hessian in z.
            z = Q @ starts[i]
            for it in range(MAX_ITER + 1):
                g = 4 * w * z * (z * z - 1)
                r = np.sqrt(np.sum(g * g))
                if not np.isfinite(r):
                    break
                if r <= TOL:
                    result[i] = Q.T @ z
                    residuals[i] = r
                    break
                if it == MAX_ITER:
                    break
                h = w * (12 * z * z - 4)
                accepted = False
                for method in range(2):
                    if method == 0:
                        if np.any(h == 0):
                            continue
                        direction = -g / h
                    else:
                        direction = -h * g
                    if (
                        not np.all(np.isfinite(direction))
                        or np.sum(direction * direction) == 0
                    ):
                        continue
                    alpha = 1.0
                    for ls in range(30):
                        trial = z + alpha * direction
                        tg = 4 * w * trial * (trial * trial - 1)
                        tr = np.sqrt(np.sum(tg * tg))
                        if np.isfinite(tr) and tr < r:
                            z = trial
                            accepted = True
                            break
                        alpha *= 0.5
                    if accepted:
                        break
                if not accepted:
                    break
        return result, residuals

    def call(c, starts, threads):
        numba.set_num_threads(threads)
        xs, rs = solve(starts, c["Q"], c["w"])
        keep = np.isfinite(rs)
        return aggregate(xs[keep], rs[keep], c["Q"], c["w"])

    return numba, call


def rust_solve(c, starts, workers):
    r = critical_points(
        c["p"],
        starts,
        workers=workers,
        grad_tol=TOL,
        dedup_tol=DEDUP,
        max_iter=MAX_ITER,
        tolerance_mode="absolute",
    )
    return [(np.asarray(p.x), p.kind, p.hits) for p in r.points]


def evaluate(c, points, n):
    found = set()
    wrong = 0
    unmatched = 0
    max_res = 0.0
    max_dist = 0.0
    hits = 0
    for x, k, count in points:
        x = np.asarray(x)
        hits += count
        distances = np.linalg.norm(c["exact"] - x, axis=1)
        i = int(np.argmin(distances))
        dist = float(distances[i])
        max_dist = max(max_dist, dist)
        z = c["Q"] @ x
        res = float(np.linalg.norm(4 * c["w"] * z * (z * z - 1)))
        max_res = max(max_res, res)
        if dist > DEDUP:
            unmatched += 1
            continue
        found.add(i)
        if c["kinds"][i] != k:
            wrong += 1
    return dict(
        expected_roots=len(c["exact"]),
        found_roots=len(found),
        unique_points=len(points),
        unmatched_points=unmatched,
        duplicate_root_representatives=len(points) - unmatched - len(found),
        wrong_classifications=wrong,
        converged=hits,
        starts=n,
        convergence_rate=hits / n,
        max_analytic_gradient_residual=max_res,
        max_distance_to_known_root=max_dist,
    )


def timed(fn, repeats):
    warm = fn()  # Exclude first-call compilation and initialization for every backend.
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return out, times


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--starts", nargs="+", type=int, default=[1000, 10000])
    ap.add_argument("--stress-starts", type=int, default=3000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--workers", nargs="+", type=int, default=[1, 4, 16, 24, 0])
    ap.add_argument("--reference-only", action="store_true")
    ap.add_argument("--skip-numba", action="store_true")
    ap.add_argument("--output", default="rotated_quartics_results.json")
    a = ap.parse_args()
    if min(*a.starts, a.stress_starts, a.repeats) <= 0 or any(
        w < 0 or w > 256 for w in a.workers
    ):
        ap.error("invalid workloads or workers")
    nb = None
    if not a.skip_numba:
        try:
            nb, nbcall = make_numba()
        except ImportError as e:
            print("Numba unavailable; skipping:", e, flush=True)
    cases = [
        make_case("separable_2d", 2),
        make_case("rotated_2d", 2, True),
        make_case("rotated_3d", 3, True),
        make_case("anisotropic_3d", 3, True, [0.2, 1.0, 5.0]),
        make_case("rotated_4d", 4, True),
    ]
    meta = dict(
        imci_version=version("imci-landscape"),
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        numba=nb.__version__ if nb else None,
        seed=42,
        grad_tol=TOL,
        dedup_tol=DEDUP,
        max_iter=MAX_ITER,
        repeats=a.repeats,
        rows=[],
    )
    for c in cases:
        for n in a.starts if c["name"] == "separable_2d" else [a.stress_starts]:
            starts = np.random.default_rng(42).uniform(-2, 2, (n, c["d"]))
            jobs = [("scipy_specialized", 1, lambda: scipy_solve(c, starts))]
            if not a.reference_only:
                jobs += [
                    ("imci", w, lambda w=w: rust_solve(c, starts, w)) for w in a.workers
                ]
            if nb:
                threads = sorted(
                    {w for w in a.workers if 0 < w <= nb.config.NUMBA_NUM_THREADS} | {1}
                )
                jobs += [
                    ("numba_specialized", w, lambda w=w: nbcall(c, starts, w))
                    for w in threads
                ]
            for backend, w, fn in jobs:
                points, ts = timed(fn, a.repeats)
                row = dict(
                    case=c["name"],
                    dimension=c["d"],
                    polynomial_terms=len(c["p"]._coefficients),
                    backend=backend,
                    workers=w,
                    median_seconds=statistics.median(ts),
                    seconds=ts,
                    **evaluate(c, points, n),
                )
                meta["rows"].append(row)
                print(
                    json.dumps({k: v for k, v in row.items() if k != "seconds"}),
                    flush=True,
                )
                Path(a.output).write_text(
                    json.dumps(meta, indent=2, allow_nan=False) + "\n"
                )
    print("Saved", a.output)


if __name__ == "__main__":
    main()
