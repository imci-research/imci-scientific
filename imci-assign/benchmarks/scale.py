"""Benchmark weighted-budget assignment on seeded sparse graphs."""

import argparse
import csv
from time import perf_counter

import numpy as np

from imci.assign import solve_sparse


def instance(n, k, degree, seed):
    rng = np.random.default_rng(seed)
    old = np.arange(n, dtype=np.int64) % k
    # Cyclic candidate graph with a feasible initial flow.
    dst = np.sort((old[:, None] + np.arange(degree)) % k, axis=1)
    costs = rng.integers(0, 1000, (n, degree), dtype=np.int64)
    a = rng.integers(1, 10, n, dtype=np.int64)
    ptr = np.arange(0, n * degree + 1, degree, dtype=np.int64)
    return ptr, dst.ravel(), costs.ravel(), old, a, np.bincount(old, minlength=k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="benchmark.csv")
    parser.add_argument("--require-progress", action="store_true")
    parser.add_argument("--work-limit", type=int, default=300_000_000)
    parser.add_argument("--gap-target", type=float, default=None)
    parser.add_argument("--recover-cycles", action="store_true")
    parser.add_argument("--recovery-only", action="store_true")
    args = parser.parse_args()
    modes = [(False, None), (True, None)]
    if args.gap_target is not None:
        modes.append((True, args.gap_target))
    modes = [(warm, target, False) for warm, target in modes]
    if args.recover_cycles or args.recovery_only:
        modes.append((True, args.gap_target, True))
    if args.recovery_only:
        modes = [(True, args.gap_target, False), (True, args.gap_target, True)]
    rows = []
    for n, k, degree in [(1024, 64, 5), (16384, 256, 5), (100000, 1024, 5)]:
        ptr, dst, d, old, a, cap = instance(n, k, degree, 42)
        budget = int(a.sum() // 5)
        for warm, target, recovery in modes:
            t = perf_counter()
            result = solve_sparse(
                ptr, dst, d, old, a, cap, budget, bisections=16,
                work_limit=args.work_limit, warm_prices=warm, gap_target=target,
                recover_cycles=recovery,
            )
            elapsed = perf_counter() - t
            assert np.array_equal(np.bincount(result.labels, minlength=k), cap)
            assert result.migration == a[result.labels != old].sum() <= budget
            selected = dst == np.repeat(result.labels, degree)
            assert selected.sum() == n and result.objective == float(d[selected].sum())
            assert result.lower_bound <= result.objective + 1e-6
            initial = float(d[dst == np.repeat(old, degree)].sum())
            assert result.initial_objective == initial
            gap = result.normalized_gap
            if result.status == "gap_target":
                assert target is not None and gap <= target
            row = dict(
                n=n, k=k, edges=len(dst), warm_prices=warm, gap_target=target,
                recover_cycles=recovery,
                seconds=elapsed, objective=result.objective,
                lower_bound=result.lower_bound, migration=result.migration,
                budget=budget, gap=gap, status=result.status, work=result.work,
                work_limit=args.work_limit, flow_solves=result.flow_solves,
            )
            rows.append(row)
            print(row, flush=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if args.require_progress and any(
        r["flow_solves"] == 0 or r["gap"] > 0.01 for r in rows
    ):
        raise SystemExit("budgeted scaling gate failed")


if __name__ == "__main__":
    main()
