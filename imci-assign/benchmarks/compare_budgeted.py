"""Compare identical budget-constrained sparse assignment formulations."""

import argparse
import json
from time import perf_counter

import numpy as np
from ortools.sat.python import cp_model

from imci.assign import solve_sparse


def instance(n, k, degree, seed, topology):
    rng = np.random.default_rng(seed)
    old = np.arange(n, dtype=np.int64) % k
    if topology == "cyclic":
        stride = np.ones(n, dtype=np.int64)
    else:
        # Odd strides give distinct destinations when k is a power of two.
        stride = 2*rng.integers(0, k//2, n, dtype=np.int64)+1
    dst = np.sort((old[:, None]+stride[:, None]*np.arange(degree)) % k, axis=1)
    d = rng.integers(0, 1000, (n, degree), dtype=np.int64)
    a = rng.integers(1, 10, n, dtype=np.int64)
    ptr = np.arange(0, n*degree+1, degree, dtype=np.int64)
    cap = np.bincount(old, minlength=k)
    return ptr, dst.ravel(), d.ravel(), old, a, cap


def validate(z, ptr, dst, d, old, a, cap, budget):
    assert np.array_equal(np.bincount(z, minlength=len(cap)), cap)
    rows = np.repeat(np.arange(len(old)), np.diff(ptr))
    selected = dst == z[rows]
    assert selected.sum() == len(old)
    moved = int(a[z != old].sum())
    assert moved <= budget
    return int(d[selected].sum()), moved


def reference(ptr, dst, d, old, a, cap, budget, seconds, workers):
    start = perf_counter()
    model = cp_model.CpModel()
    edges = [model.new_bool_var("") for _ in dst]
    rows = np.repeat(np.arange(len(old)), np.diff(ptr))
    historical = dst == old[rows]
    for i in range(len(old)):
        model.add_exactly_one(edges[ptr[i]:ptr[i+1]])
    order = np.argsort(dst, kind="stable")
    counts = np.bincount(dst, minlength=len(cap))
    offsets = np.r_[0, np.cumsum(counts)]
    for j in range(len(cap)):
        model.add(sum(edges[e] for e in order[offsets[j]:offsets[j+1]]) == int(cap[j]))
    moved = np.flatnonzero(~historical)
    model.add(cp_model.LinearExpr.weighted_sum(
        [edges[e] for e in moved], a[rows[moved]].tolist(),
    ) <= budget)
    model.minimize(cp_model.LinearExpr.weighted_sum(edges, d.tolist()))
    for e, v in zip(edges, historical):
        model.add_hint(e, int(v))
    setup = perf_counter()-start
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = 42
    start = perf_counter()
    status = solver.solve(model)
    elapsed = perf_counter()-start
    if status in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
        raise RuntimeError(solver.status_name(status))
    objective = migration = bound = None
    if status in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        selected = np.array([solver.boolean_value(e) for e in edges], dtype=bool)
        assert np.array_equal(rows[selected], np.arange(len(old)))
        objective, migration = validate(dst[selected], ptr, dst, d, old, a, cap, budget)
        assert objective == round(solver.objective_value)
        bound = float(solver.best_objective_bound)
    return dict(method="ortools_cp_sat", setup_seconds=setup, solve_seconds=elapsed,
                seconds=setup+elapsed, status=solver.status_name(status),
                objective=objective, migration=migration, lower_bound=bound)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--tolerance", nargs="+", type=float, default=[0.0])
    parser.add_argument("--search", nargs="+", choices=["bisection", "secant"],
                        default=["bisection"])
    parser.add_argument("--reference-seconds", type=float, default=20)
    parser.add_argument("--reference-workers", type=int, default=4)
    parser.add_argument("--work-limit", type=int, default=3_000_000_000)
    parser.add_argument("--output", default="budgeted.json")
    args = parser.parse_args()
    cases = [(1024, 64, 5), (4096, 128, 9)]
    if args.large:
        cases = [(100000, 1024, 9), (1000000, 4096, 9)]
    results = []
    for n, k, degree in cases:
        for topology in (("dispersed",) if args.large else ("cyclic", "dispersed")):
            ptr, dst, d, old, a, cap = instance(n, k, degree, 42, topology)
            budget = int(a.sum()//5)
            initial = int(d[dst == np.repeat(old, degree)].sum())
            methods = []
            modes = [(True, tol, search) for tol in args.tolerance for search in args.search]
            if not args.large and 0.0 in args.tolerance:
                modes.insert(0, (False, 0.0, "bisection"))
            for recover, tol, search in modes:
                start = perf_counter()
                r = solve_sparse(ptr, dst, d, old, a, cap, budget,
                                 recover_cycles=recover, gap_target=0.005,
                                 bisections=16, work_limit=args.work_limit,
                                 transport_tolerance=tol, multiplier_search=search)
                elapsed = perf_counter()-start
                objective, migration = validate(r.labels, ptr, dst, d, old, a, cap, budget)
                assert r.objective == objective and r.migration == migration
                assert r.lower_bound <= objective+1e-6
                methods.append(dict(method="imci_recovery" if recover else "imci",
                                    transport_tolerance=tol, multiplier_search=search,
                                    seconds=elapsed, objective=objective,
                                    migration=migration, lower_bound=r.lower_bound,
                                    status=r.status, work=r.work, flow_solves=r.flow_solves))
            if not args.large:
                methods.append(reference(ptr, dst, d, old, a, cap, budget,
                                         args.reference_seconds, args.reference_workers))
            upper = min(r["objective"] for r in methods if r["objective"] is not None)
            lower = max(r["lower_bound"] for r in methods if r["lower_bound"] is not None)
            assert lower <= upper+1e-6
            for r in methods:
                if r["objective"] is not None:
                    r["common_bound_gap"] = (
                        (r["objective"]-lower)/(initial-lower)
                        if initial > lower else None
                    )
            row = dict(n=n, k=k, edges=len(dst), topology=topology, budget=budget,
                       initial_objective=initial, best_objective=upper,
                       best_lower_bound=lower, methods=methods)
            results.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            with open(args.output, "w") as f:
                json.dump(dict(results=results, work_limit=args.work_limit,
                               reference_seconds=args.reference_seconds,
                               reference_workers=args.reference_workers,
                               seed=42), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
