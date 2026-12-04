"""Candidate construction and vector assignment on synthetic embeddings."""

import argparse
import csv
from time import perf_counter

import numpy as np

from imci.assign import build_candidates, solve_vectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="vectors.csv")
    args = parser.parse_args()
    rows = []
    rng = np.random.default_rng(42)
    for n, k, dim in [(4096, 128, 32), (16384, 256, 32), (100000, 1024, 32), (100000, 1024, 128)]:
        c = rng.normal(size=(k, dim))
        old = np.arange(n) % k
        x = c[old] + rng.normal(size=(n, dim))
        serial = None
        for workers in (1, 2, 4):
            t = perf_counter()
            graph = build_candidates(x, c, old, candidate_count=8, workers=workers)
            elapsed = perf_counter()-t
            if serial is None:
                serial = graph
            else:
                for name in ("indptr", "indices", "costs"):
                    np.testing.assert_array_equal(getattr(serial, name), getattr(graph, name))
            row = dict(n=n, k=k, dim=dim, edges=graph.edges, workers=workers,
                       seconds=elapsed, mode="candidates",
                       objective=None, lower_bound=None, gap=None, status=None)
            assert graph.edges <= n*9
            assert np.isfinite(graph.costs).all()
            rows.append(row)
            print(row, flush=True)
        if n == 4096:
            # Perturb the deployed centers without changing historical labels.
            c = c + 1.5*rng.normal(size=c.shape)
            a = np.ones(n, dtype=np.int64)
            cap = np.bincount(old, minlength=k)
            t = perf_counter()
            r = solve_vectors(x, c, old, a, cap, n//5, candidate_count=8,
                              max_rounds=3, work_limit=300_000_000, bisections=16, workers=4)
            assert np.array_equal(np.bincount(r.labels, minlength=k), cap)
            assert r.migration <= n//5
            assert np.isclose(r.objective, ((x-c[r.labels])**2).sum())
            row = dict(n=n, k=k, dim=dim, edges=r.graph.edges, workers=4,
                       seconds=perf_counter()-t, mode="assignment",
                       objective=r.objective, lower_bound=r.lower_bound,
                       gap=r.normalized_gap, status=r.status)
            rows.append(row)
            print(row, flush=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
