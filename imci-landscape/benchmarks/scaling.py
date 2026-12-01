#!/usr/bin/env python3
"""Compare coefficient-normalized and absolute tolerances on matched starts."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import platform
import statistics
import time
import numpy as np
from imci.landscape import Polynomial, critical_points, _native
from imci.landscape.api import _normalized_model
from cases import (
    coupled,
    close_roots,
    diagnostics,
    EIG_ATOL,
    EIG_RTOL,
    MATCH,
    make_starts,
)


def specs():
    # factor is the multiplier relative to the analytic base potential.
    for scale in (1e-12, 1e-8, 1.0, 1e8, 1e12):
        c = close_roots(1.0)
        yield c, "scale_raw", scale, scale, 1e-10, 100, "uniform"
        yield c, "scale_normalized", scale, scale, 1e-10, 100, "uniform"
    c = close_roots(0.001)
    for tol in (1e-10, 1e-12, 1e-14):
        for mode in ("uniform", "targeted"):
            yield c, "close_roots", 1.0, 1.0, tol, 100, mode
            yield c, "close_roots_normalized", 1.0, 1.0, tol, 100, mode
    for a in (1.9999, 2.0001):
        c = coupled(a)
        for tol in (1e-10, 1e-14):
            for budget in (100, 300, 1000):
                yield c, "iteration_budget", 1.0, 1.0, tol, budget, "uniform"
                yield c, "iteration_budget_normalized", 1.0, 1.0, tol, budget, "uniform"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--starts", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output", default="scaling_results.json")
    args = ap.parse_args()
    if args.starts < 1 or args.repeats < 1 or not 0 <= args.workers <= 256:
        ap.error("invalid arguments")
    meta = dict(
        imci_version=version("imci-landscape"),
        platform=platform.platform(),
        numpy=np.__version__,
        python=platform.python_version(),
        starts=args.starts,
        seeds=args.seeds,
        workers=args.workers,
        repeats=args.repeats,
        spatial_match_tol=MATCH,
        eig_atol=EIG_ATOL,
        eig_rtol=EIG_RTOL,
        rows=[],
    )
    for c, experiment, scale, factor, tol, budget, mode in specs():
        p = Polynomial.from_terms({k: factor * v for k, v in c["terms"].items()})
        tolerance_mode = (
            "normalized" if experiment.endswith("_normalized") else "absolute"
        )
        if tolerance_mode == "normalized":
            audit_p, coefficient_scale, offset = _normalized_model(p)
        else:
            audit_p, coefficient_scale, offset = p, 1.0, 0.0
        equivalent_base_grad_tol = tol * coefficient_scale / factor
        for seed in args.seeds:
            starts = make_starts(c, args.starts, seed, mode)

            def run():
                return critical_points(
                    p,
                    starts,
                    workers=args.workers,
                    grad_tol=tol,
                    dedup_tol=1e-5,
                    max_iter=budget,
                    eig_atol=EIG_ATOL,
                    eig_rtol=EIG_RTOL,
                    tolerance_mode=tolerance_mode,
                )

            run()
            times = []
            for _ in range(args.repeats):
                t = time.perf_counter()
                result = run()
                times.append(time.perf_counter() - t)
            raw = _native.search(
                audit_p._coefficients,
                audit_p._exponents,
                starts,
                tol,
                EIG_ATOL,
                EIG_RTOL,
                budget,
                args.workers,
            )
            statuses = dict(Counter(s for s, v in raw))
            indiv = [(v[0], v[4], 1) for s, v in raw if v is not None]
            agg = [(q.x, q.kind, q.hits) for q in result.points]
            # Audit the base Hessian and residuals using equivalent_base_grad_tol.
            row = dict(
                case=c["name"],
                experiment=experiment,
                original_scale=scale,
                solver_scale=factor / coefficient_scale,
                tolerance_mode=tolerance_mode,
                coefficient_scale=coefficient_scale,
                grad_tol=tol,
                equivalent_base_grad_tol=equivalent_base_grad_tol,
                max_iter=budget,
                start_mode=mode,
                seed=seed,
                median_seconds=statistics.median(times),
                seconds=times,
                statuses=dict(result.statuses),
                raw_statuses=statuses,
                status_parity=dict(result.statuses) == statuses,
                hit_accounting=sum(h for x, k, h in agg)
                == len(indiv)
                == statuses.get("converged", 0),
                representatives=diagnostics(c, agg, equivalent_base_grad_tol),
                individual=diagnostics(c, indiv, equivalent_base_grad_tol),
            )
            # Compare restored values and derivatives in base units.
            max_residual_difference = max_eigen_difference = max_value_difference = 0.0
            for q in result.points:
                x = np.asarray(q.x)
                base_g, base_h = c["gh"](x)
                base_value = sum(
                    v * np.prod(x ** np.asarray(k)) for k, v in c["terms"].items()
                )
                max_residual_difference = max(
                    max_residual_difference,
                    abs(q.residual / factor - np.linalg.norm(base_g)),
                )
                max_eigen_difference = max(
                    max_eigen_difference,
                    float(
                        np.max(
                            np.abs(
                                np.asarray(q.eigenvalues) / factor
                                - np.linalg.eigvalsh(base_h)
                            )
                        )
                    ),
                )
                max_value_difference = max(
                    max_value_difference, abs(q.value / factor - base_value)
                )
            row["physical_units_audit"] = dict(
                max_base_residual_difference=max_residual_difference,
                max_base_eigenvalue_difference=max_eigen_difference,
                max_base_value_difference=max_value_difference,
            )
            meta["rows"].append(row)
            Path(args.output).write_text(
                json.dumps(meta, indent=2, allow_nan=False) + "\n"
            )
            i = row["individual"]
            r = row["representatives"]
            print(
                experiment,
                c["name"],
                scale,
                seed,
                tol,
                budget,
                mode,
                "converged",
                statuses.get("converged", 0),
                "roots",
                r["found_roots"],
                "reported",
                r["reported_points"],
                "inaccurate",
                i["spatially_inaccurate_hits"],
                "class errors",
                i["wrong_classification_hits"],
                flush=True,
            )
    print("Saved", args.output)


if __name__ == "__main__":
    main()
