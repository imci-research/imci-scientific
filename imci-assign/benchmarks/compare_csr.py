"""Compare sorted CSR union with the former global-sort implementation."""

import argparse
import json
from time import perf_counter

import numpy as np

from imci.assign._vectors import CandidateGraph, _union


def reference(a, b):
    n = len(a.indptr)-1
    rows = np.concatenate([
        np.repeat(np.arange(n), np.diff(a.indptr)),
        np.repeat(np.arange(n), np.diff(b.indptr)),
    ])
    dst = np.concatenate([a.indices, b.indices])
    costs = np.concatenate([a.costs, b.costs])
    order = np.lexsort((dst, rows))
    rows, dst, costs = rows[order], dst[order], costs[order]
    keep = np.r_[True, (rows[1:] != rows[:-1]) | (dst[1:] != dst[:-1])]
    rows, dst, costs = rows[keep], dst[keep], costs[keep]
    ptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))]
    return CandidateGraph(ptr, dst, costs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[100000, 1000000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="csr.json")
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 1 for n in args.rows):
        parser.error("positive row and repeat counts required")
    results = []
    rng = np.random.default_rng(42)
    for n in args.rows:
        k, width = 4096, 9
        offsets = rng.integers(0, k, n, dtype=np.int64)
        ptr = np.arange(0, n*width+1, width, dtype=np.int64)
        def graph(shift):
            dst = np.sort((offsets[:, None]+np.arange(width)+shift)%k, axis=1).ravel()
            return CandidateGraph(ptr, dst, rng.random(n*width))
        a, b = graph(0), graph(4)
        expected = reference(a, b)
        actual = _union(a, b)
        for field in ("indptr", "indices", "costs"):
            np.testing.assert_array_equal(getattr(expected, field), getattr(actual, field))
        edges = actual.edges
        del expected, actual
        timings = {"global_sort": [], "native_merge": []}
        for repeat in range(args.repeats):
            methods = [("global_sort", reference), ("native_merge", _union)]
            if repeat % 2:
                methods.reverse()
            for name, fn in methods:
                start = perf_counter()
                result = fn(a, b)
                timings[name].append(perf_counter()-start)
                assert result.edges == edges
                del result
        row = dict(n=n, input_edges=a.edges+b.edges, union_edges=edges,
                   seconds=timings, median_seconds={k: float(np.median(v)) for k,v in timings.items()},
                   full_agreement=True)
        results.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    with open(args.output, "w") as f:
        json.dump(dict(results=results), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
