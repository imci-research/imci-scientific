"""Stage timings for CUDA candidate scans.

Synchronized diagnostic timings are separate from ordinary scan timings.
"""

import argparse
import json
import platform
from collections import defaultdict
from time import perf_counter

import cupy as cp
import numpy as np

from imci.assign._cuda import CudaVectorCosts


class ScanProfile:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.counts = defaultdict(int)
        cp.cuda.get_current_stream().synchronize()
        self.start = perf_counter()
        self.previous = self.start

    def add(self, name, count):
        self.counts[name] += count

    def mark(self, stage, synchronize=True):
        if synchronize:
            cp.cuda.get_current_stream().synchronize()
        now = perf_counter()
        self.seconds[stage] += now-self.previous
        self.previous = now

    def result(self):
        elapsed = perf_counter()-self.start
        return dict(
            seconds=elapsed,
            stages=dict(self.seconds),
            counts=dict(self.counts),
            unclassified_seconds=elapsed-sum(self.seconds.values()),
        )


def check(expected, actual):
    for a, b in zip(expected[:3], actual[:3]):
        np.testing.assert_array_equal(a, b)
    assert expected[3] == actual[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--width", type=int, nargs="+", default=[8])
    parser.add_argument("--tile-pairs", type=int, nargs="+",
                        default=[262144, 1048576, 4194304])
    parser.add_argument("--backend", nargs="+", choices=["fused", "gemm"],
                        default=["fused", "gemm"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--distribution", choices=["normal", "clustered"], default="normal")
    parser.add_argument("--reduced-costs", action="store_true")
    parser.add_argument("--output", default="cuda-profile.json")
    args = parser.parse_args()
    if not (
        args.n > 0 and args.k > 0 and args.dim > 0 and args.repeats > 0
        and all(1 <= w <= args.k for w in args.width)
        and all(args.k <= t <= 2**27 for t in args.tile_pairs)
    ):
        parser.error("invalid scan dimensions or controls")
    rng = np.random.default_rng(42)
    n, k, dim = args.n, args.k, args.dim
    c = rng.standard_normal((k, dim), dtype=np.float32).astype(np.float64)
    old = np.arange(n, dtype=np.int64) % k
    x = rng.standard_normal((n, dim), dtype=np.float32).astype(np.float64)
    if args.distribution == "clustered":
        for first in range(0, n, 65536):
            last = min(n, first+65536)
            x[first:last] *= 0.1
            x[first:last] += c[old[first:last]]
    weights = rng.integers(1, 6, n) if args.reduced_costs else np.zeros(n)
    p = rng.normal(size=k) if args.reduced_costs else np.zeros(k)
    multiplier = 0.75 if args.reduced_costs else 0.0
    results = []
    with cp.cuda.Device(args.device):
        stream = cp.cuda.get_current_stream()
        props = cp.cuda.runtime.getDeviceProperties(args.device)
        name = props["name"]
        if isinstance(name, bytes):
            name = name.decode()
        metadata = dict(
            gpu=str(name), capability=[props["major"], props["minor"]],
            driver=cp.cuda.runtime.driverGetVersion(),
            runtime=cp.cuda.runtime.runtimeGetVersion(),
            cupy=cp.__version__, numpy=np.__version__, platform=platform.platform(),
            n=n, k=k, dim=dim, distribution=args.distribution,
            reduced_costs=args.reduced_costs, repeats=args.repeats, seed=42,
            memory_note="CuPy pool retained bytes, not peak device memory",
        )
        for width in args.width:
            reference_model = CudaVectorCosts(x, c, old, weights, args.device, 1048576)
            reference = reference_model.scan(width, p, multiplier)
            del reference_model
            for tile_pairs in args.tile_pairs:
                for precision in args.backend:
                    warm_n = min(n, tile_pairs//k)
                    warm = CudaVectorCosts(
                        x[:warm_n], c, old[:warm_n], weights[:warm_n],
                        args.device, tile_pairs, precision=precision,
                    )
                    warm.scan(width, p, multiplier)
                    del warm
                    stream.synchronize()
                    pool = cp.get_default_memory_pool()
                    pool.free_all_blocks()
                    start = perf_counter()
                    model = CudaVectorCosts(
                        x, c, old, weights, args.device, tile_pairs, precision=precision,
                    )
                    stream.synchronize()
                    setup = perf_counter()-start
                    timings = []
                    for _ in range(args.repeats):
                        start = perf_counter()
                        graph = model.scan(width, p, multiplier)
                        stream.synchronize()
                        timings.append(perf_counter()-start)
                        check(reference, graph)
                        del graph
                    profile = ScanProfile()
                    model.profile = profile
                    graph = model.scan(width, p, multiplier)
                    diagnostics = profile.result()
                    model.profile = None
                    check(reference, graph)
                    result = dict(
                        backend=precision, width=width, tile_pairs=tile_pairs,
                        tile_rows=model.tile_rows, setup_seconds=setup,
                        scan_seconds=timings,
                        median_scan_seconds=float(np.median(timings)),
                        profile=diagnostics, full_agreement=True,
                        retained_pool_bytes=pool.total_bytes(),
                        live_pool_bytes=pool.used_bytes(),
                        edges=len(graph[1]),
                    )
                    results.append(result)
                    print(json.dumps(result, allow_nan=False), flush=True)
                    del graph, model
            del reference
    with open(args.output, "w") as f:
        json.dump(dict(metadata=metadata, results=results), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
