"""Bounded-memory CUDA scans with complete FP64 reference agreement."""

import argparse
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10_000_000)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--batch-rows", type=int, default=250_000)
    parser.add_argument("--tile-pairs", type=int, default=4_194_304)
    parser.add_argument("--backend", nargs="+", choices=["fused", "gemm"], default=["gemm"])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="cuda-stream.json")
    args = parser.parse_args()
    if not (args.n > 0 and args.batch_rows > 0 and args.dim > 0
            and 1 <= args.width <= args.k and args.k <= args.tile_pairs <= 2**27
            and args.device >= 0 and len(set(args.backend)) == len(args.backend)):
        parser.error("invalid scan dimensions or controls")

    import cupy as cp
    from imci.assign._cuda import CudaVectorCosts

    rng = np.random.default_rng(args.seed)
    wrng = np.random.default_rng(args.seed+1)
    centers = rng.standard_normal((args.k, args.dim), dtype=np.float32).astype(np.float64)
    potential = rng.normal(size=args.k)
    multiplier = 0.75
    methods = ["fp64", *args.backend]
    output = Path(args.output)
    metadata = dict(vars(args), numpy=np.__version__, cupy=cp.__version__,
                    platform=platform.platform(), multiplier=multiplier,
                    memory_note="CuPy retained pool bytes after each scan, not peak device memory")
    rows = []
    with cp.cuda.Device(args.device):
        props = cp.cuda.runtime.getDeviceProperties(args.device)
        name = props["name"]
        metadata.update(gpu=name.decode() if isinstance(name, bytes) else str(name),
                        capability=[props["major"], props["minor"]],
                        driver=cp.cuda.runtime.driverGetVersion(),
                        runtime=cp.cuda.runtime.runtimeGetVersion())
        device = cp.cuda.Device(args.device)
        pool = cp.get_default_memory_pool()

        def scan(x, old, a, precision):
            pool.free_all_blocks()
            device.synchronize()
            start = perf_counter()
            model = CudaVectorCosts(
                x, centers, old, a, args.device, args.tile_pairs,
                precision=precision,
            )
            device.synchronize()
            setup = perf_counter()-start
            start = perf_counter()
            graph = model.scan(args.width, potential, multiplier)
            device.synchronize()
            elapsed = perf_counter()-start
            stats = dict(setup_seconds=setup, scan_seconds=elapsed,
                         edges=len(graph[1]), row_minimum_sum=graph[3],
                         gemm_tiles=model.gemm_tiles,
                         fused_fallback_tiles=model.fused_fallback_tiles,
                         retained_pool_bytes=pool.total_bytes())
            del model
            return graph, stats

        # Compile and warm each backend on the measurement tile shape.
        warm_n = min(args.n, args.batch_rows, args.tile_pairs//args.k)
        warm = np.random.default_rng(args.seed+2).standard_normal(
            (warm_n, args.dim), dtype=np.float32,
        ).astype(np.float64)
        warm_old = np.arange(warm_n, dtype=np.int64) % args.k
        warm_a = np.ones(warm_n, dtype=np.float64)
        for method in methods:
            graph, _ = scan(warm, warm_old, warm_a, method)
            del graph
        del warm, warm_old, warm_a

        for first in range(0, args.n, args.batch_rows):
            last = min(first+args.batch_rows, args.n)
            x = rng.standard_normal((last-first, args.dim), dtype=np.float32).astype(np.float64)
            old = np.arange(first, last, dtype=np.int64) % args.k
            a = wrng.integers(1, 6, last-first, dtype=np.int64)
            reference, baseline = scan(x, old, a, "fp64")
            assert reference[0].shape == (last-first+1,)
            assert reference[0][-1] == len(reference[1])
            assert len(reference[1]) <= (last-first)*min(args.width+1, args.k)
            batch = dict(first=first, last=last, methods={"fp64": baseline})
            for method in methods[1:]:
                actual, stats = scan(x, old, a, method)
                for expected, observed in zip(reference[:3], actual[:3]):
                    np.testing.assert_array_equal(expected, observed)
                assert actual[3] == reference[3]
                stats["full_agreement"] = True
                batch["methods"][method] = stats
                del actual
            rows.append(batch)
            del reference, x, old, a
            print(json.dumps(batch, allow_nan=False), flush=True)
            summary = {}
            covered = sum(r["last"]-r["first"] for r in rows)
            for method in methods:
                records = [r["methods"][method] for r in rows]
                setup = math.fsum(r["setup_seconds"] for r in records)
                elapsed = math.fsum(r["scan_seconds"] for r in records)
                summary[method] = dict(
                    setup_seconds=setup, scan_seconds=elapsed,
                    total_seconds=setup+elapsed,
                    edges=sum(r["edges"] for r in records),
                    row_minimum_sum=math.fsum(r["row_minimum_sum"] for r in records),
                    rows_per_second=covered/(setup+elapsed),
                    pairs_per_second=covered*args.k/(setup+elapsed),
                    gemm_tiles=sum(r["gemm_tiles"] for r in records),
                    fused_fallback_tiles=sum(r["fused_fallback_tiles"] for r in records),
                    max_retained_pool_bytes=max(r["retained_pool_bytes"] for r in records),
                    full_agreement=method != "fp64",
                )
            output.write_text(json.dumps(dict(metadata=metadata, completed_rows=covered,
                                              batches=rows, summary=summary),
                                         indent=2, allow_nan=False))
    assert covered == args.n
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
