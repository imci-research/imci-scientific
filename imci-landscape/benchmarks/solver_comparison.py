#!/usr/bin/env python3
"""Matched gradient-root solver experiments."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import os
import statistics
import time
import numpy as np
from imci.landscape import Polynomial, critical_points, _native
from imci.landscape.api import _normalized_model
from cases import (
    coupled,
    close_roots,
    shear,
    diagnostics,
    EIG_ATOL,
    EIG_RTOL,
    make_starts,
)


def specs():
    for a in (1.0, 0.001):
        for scale in (1e-12, 1.0, 1e12):
            yield close_roots(a), scale, 100, "uniform"
            if a == 0.001:
                yield close_roots(a), scale, 100, "targeted"
    for c in (1.0, 3.0, 1.9999, 2.0001):
        yield coupled(c), 1.0, 100, "uniform"
        if abs(c - 2) < 0.01:
            yield coupled(c), 1.0, 300, "uniform"
    yield shear(3.0), 1.0, 100, "uniform"


def main(globalization=True):
    ap = argparse.ArgumentParser(
        description=__doc__
        if globalization
        else "Newton correction tolerance comparison."
    )
    ap.add_argument("--starts", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument(
        "--output",
        default="globalization_results.json"
        if globalization
        else "convergence_results.json",
    )
    a = ap.parse_args()
    if a.starts < 1 or a.repeats < 1 or not 0 <= a.workers <= 256:
        ap.error("invalid arguments")
    meta = dict(
        imci_version=version("imci-landscape"),
        platform=platform.platform(),
        numpy=np.__version__,
        python=platform.python_version(),
        starts=a.starts,
        seeds=a.seeds,
        workers=a.workers,
        repeats=a.repeats,
        grad_tol=1e-10,
        rows=[],
    )
    try:
        meta["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        meta["git_dirty"] = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        meta["git_commit"] = None
        meta["git_dirty"] = None
    meta["cpu_count"] = os.cpu_count()
    meta["thread_env"] = {
        k: os.environ.get(k)
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS")
    }
    for c, scale, budget, mode in specs():
        p = Polynomial.from_terms({k: scale * v for k, v in c["terms"].items()})
        normalized, s, _ = _normalized_model(p)
        for seed in a.seeds:
            starts = make_starts(c, a.starts, seed, mode)
            if globalization:
                methods = ["newton", "dogleg", "regularized"]
                shift = a.seeds.index(seed) % len(methods)
                settings = [(m, 1e-8) for m in methods[shift:] + methods[:shift]]
            else:
                settings = [("newton", tol) for tol in (None, 1e-8, 1e-10)]
            for method, x_tol in settings:

                def run():
                    return critical_points(
                        p,
                        starts,
                        workers=a.workers,
                        max_iter=budget,
                        x_tol=x_tol,
                        method=method,
                    )

                run()
                times = []
                for _ in range(a.repeats):
                    t = time.perf_counter()
                    result = run()
                    times.append(time.perf_counter() - t)
                raw = _native.search(
                    normalized._coefficients,
                    normalized._exponents,
                    starts,
                    1e-10,
                    EIG_ATOL,
                    EIG_RTOL,
                    budget,
                    a.workers,
                    x_tol,
                    method,
                )
                statuses = dict(Counter(status for status, _ in raw))
                indiv = [(v[0], v[4], 1) for _, v in raw if v is not None]
                agg = [(q.x, q.kind, q.hits) for q in result.points]
                correction_max = 0.0
                correction_fail = 0
                correction_unavailable = 0
                above_target = 0
                iterations = []
                for _, v in raw:
                    if v is None:
                        continue
                    x = np.asarray(v[0])
                    g, h = c["gh"](x)
                    iterations.append(v[-1])
                    if (
                        x_tol is not None
                        and np.min(np.linalg.norm(c["exact"] - x, axis=1)) > x_tol
                    ):
                        above_target += 1
                    try:
                        correction = float(np.linalg.norm(np.linalg.solve(h, g)))
                    except np.linalg.LinAlgError:
                        correction_unavailable += 1
                        continue
                    if not np.isfinite(correction):
                        correction_unavailable += 1
                        continue
                    correction_max = max(correction_max, correction)
                    if x_tol is not None and correction > x_tol:
                        correction_fail += 1
                row = dict(
                    case=c["name"],
                    scale=scale,
                    start_mode=mode,
                    seed=seed,
                    max_iter=budget,
                    x_tol=x_tol,
                    method=method,
                    median_seconds=statistics.median(times),
                    seconds=times,
                    statuses=dict(result.statuses),
                    raw_statuses=statuses,
                    status_parity=dict(result.statuses) == statuses,
                    hit_accounting=sum(h for _, _, h in agg)
                    == len(indiv)
                    == statuses.get("converged", 0),
                    representatives=diagnostics(c, agg, 1e-10 * s / scale),
                    individual=diagnostics(c, indiv, 1e-10 * s / scale),
                    independent_max_correction=correction_max
                    if len(indiv) > correction_unavailable
                    else None,
                    independent_correction_exceeds_x_tol=correction_fail
                    if x_tol is not None
                    else None,
                    independent_correction_unavailable=correction_unavailable,
                    actual_distance_exceeds_x_tol=above_target
                    if x_tol is not None
                    else None,
                    median_success_iterations=statistics.median(iterations)
                    if iterations
                    else None,
                )
                meta["rows"].append(row)
                Path(a.output).write_text(
                    json.dumps(meta, indent=2, allow_nan=False) + "\n"
                )
                print(
                    c["name"],
                    scale,
                    mode,
                    seed,
                    budget,
                    method,
                    x_tol,
                    "converged",
                    statuses.get("converged", 0),
                    "roots",
                    row["representatives"]["found_roots"],
                    "max_error",
                    row["individual"]["max_distance"],
                    flush=True,
                )
    print("Saved", a.output)
