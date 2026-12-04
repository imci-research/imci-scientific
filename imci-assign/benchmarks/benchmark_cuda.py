"""Compare exact candidate scans and optional flat nearest-neighbor indexes."""

import argparse
import json
import platform
from time import perf_counter

import cupy as cp
import numpy as np

from imci.assign import build_candidates, solve_vectors


def nearest(graph, n, width):
    result = np.empty((n, width), dtype=np.int64)
    for i in range(n):
        sl = slice(graph.indptr[i], graph.indptr[i+1])
        order = np.lexsort((graph.indices[sl], graph.costs[sl]))[:width]
        result[i] = graph.indices[sl][order]
    return result


def recall(expected, actual):
    return float((expected[:, :, None] == actual[:, None, :]).any(axis=2).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100_000)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--tile-pairs", type=int, default=1_048_576)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cpu-full", action="store_true")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--full-agreement", action="store_true")
    parser.add_argument("--faiss", action="store_true")
    parser.add_argument("--cuvs", action="store_true")
    parser.add_argument("--output", default="cuda-benchmark.json")
    args = parser.parse_args()
    n, k, dim, width = args.n, args.k, args.dim, args.width
    if not (n > 0 and k > 0 and dim > 0 and 1 <= width <= k and args.repeats > 0):
        parser.error("invalid dimensions or repeat count")
    rng = np.random.default_rng(42)
    c = rng.standard_normal((k, dim), dtype=np.float32)
    old = np.arange(n, dtype=np.int64) % k
    x = rng.standard_normal((n, dim), dtype=np.float32)
    # Independent queries avoid a trivial nearest-historical fixture.
    sample = min(n, 2048)
    ref = build_candidates(x[:sample], c, old[:sample],
                           candidate_count=width, workers=args.workers)
    expected = nearest(ref, sample, width)
    results = []
    with cp.cuda.Device(args.device):
        properties = cp.cuda.runtime.getDeviceProperties(args.device)
        name = properties["name"]
        if isinstance(name, bytes):
            name = name.decode()
        metadata = dict(
            gpu=str(name), compute_capability=[properties["major"], properties["minor"]],
            driver=cp.cuda.runtime.driverGetVersion(),
            runtime=cp.cuda.runtime.runtimeGetVersion(), cupy=cp.__version__,
            numpy=np.__version__, platform=platform.platform(),
            n=n, k=k, dim=dim, width=width, tile_pairs=args.tile_pairs,
            seed=42, repeats=args.repeats, workers=args.workers,
        )
        def gpu_scan(xx, oo, backend="cuda"):
            return build_candidates(
                xx, c, oo, candidate_count=width, backend=backend,
                device=args.device, tile_pairs=args.tile_pairs,
            )

        # Separate compilation and context initialization from timed repeats.
        gpu_scan(x[:min(n, 32)], old[:min(n, 32)])
        for _ in range(args.repeats):
            t = perf_counter()
            graph = gpu_scan(x, old)
            cp.cuda.Device(args.device).synchronize()
            elapsed = perf_counter()-t
            actual = nearest(graph, sample, width)
            assert recall(expected, actual) == 1.0
            edges = int(graph.indptr[sample])
            np.testing.assert_array_equal(ref.indptr, graph.indptr[:sample+1])
            np.testing.assert_array_equal(ref.indices, graph.indices[:edges])
            np.testing.assert_allclose(ref.costs, graph.costs[:edges], rtol=2e-13)
            results.append(dict(method="imci_cuda_fp64", seconds=elapsed,
                                edges=graph.edges, recall_at_width=1.0))
        if args.mixed:
            baseline = graph if args.full_agreement else None
            gpu_scan(x[:min(n, 32)], old[:min(n, 32)], "cuda_mixed")
            for _ in range(args.repeats):
                t = perf_counter()
                graph = gpu_scan(x, old, "cuda_mixed")
                cp.cuda.Device(args.device).synchronize()
                elapsed = perf_counter()-t
                edges = int(graph.indptr[sample])
                np.testing.assert_array_equal(ref.indptr, graph.indptr[:sample+1])
                np.testing.assert_array_equal(ref.indices, graph.indices[:edges])
                np.testing.assert_allclose(ref.costs, graph.costs[:edges], rtol=2e-13)
                if baseline is not None:
                    for field in ("indptr", "indices", "costs"):
                        np.testing.assert_array_equal(getattr(baseline, field), getattr(graph, field))
                results.append(dict(method="imci_cuda_mixed", seconds=elapsed,
                                    edges=graph.edges, recall_at_width=1.0,
                                    full_agreement=baseline is not None))
        if args.cpu_full:
            for _ in range(args.repeats):
                t = perf_counter()
                graph = build_candidates(x, c, old, candidate_count=width,
                                         workers=args.workers)
                elapsed = perf_counter()-t
                results.append(dict(method="imci_cpu_fp64", seconds=elapsed,
                                    edges=graph.edges,
                                    recall_at_width=recall(expected, nearest(graph, sample, width))))
        if args.faiss:
            import faiss
            metadata["faiss"] = getattr(faiss, "__version__", "unknown")
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, args.device, faiss.IndexFlatL2(dim))
            index.add(c)
            index.search(x[:32], width)
            for _ in range(args.repeats):
                t = perf_counter()
                _, indices = index.search(x, width)
                cp.cuda.Device(args.device).synchronize()
                elapsed = perf_counter()-t
                results.append(dict(method="faiss_gpu_flat_fp32", seconds=elapsed,
                                    recall_at_width=recall(expected, indices[:sample])))
        if args.cuvs:
            from cuvs.neighbors import brute_force
            xc, cc = cp.asarray(x), cp.asarray(c)
            index = brute_force.build(cc, metric="sqeuclidean")
            brute_force.search(index, xc[:32], width)
            for _ in range(args.repeats):
                t = perf_counter()
                _, indices = brute_force.search(index, xc, width)
                indices = cp.asnumpy(cp.asarray(indices))
                cp.cuda.Device(args.device).synchronize()
                elapsed = perf_counter()-t
                results.append(dict(method="cuvs_brute_force_fp32", seconds=elapsed,
                                    recall_at_width=recall(expected, indices[:sample])))

        # Small end-to-end migration fixture, independent of the search timings.
        n2, k2 = min(n, 4096), min(k, 64, n)
        initial = np.arange(n2) % k2
        cap = np.bincount(initial, minlength=k2)
        a = np.ones(n2, dtype=np.int64)
        r = solve_vectors(
            x[:n2], c[:k2], initial, a, cap, n2//5,
            candidate_count=min(width, k2), backend="cuda", device=args.device,
            tile_pairs=args.tile_pairs, work_limit=300_000_000, max_rounds=3,
        )
        assert np.array_equal(np.bincount(r.labels, minlength=k2), cap)
        assert r.migration == a[r.labels != initial].sum() <= n2//5
        d = ((x[:n2].astype(float)-c[r.labels].astype(float))**2).sum()
        assert np.isclose(r.objective, d)
        assignment = dict(n=n2, k=k2, objective=r.objective,
                          lower_bound=r.lower_bound, gap=r.normalized_gap,
                          migration=r.migration, status=r.status, work=r.work)
    output = dict(metadata=metadata, results=results, assignment=assignment)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
