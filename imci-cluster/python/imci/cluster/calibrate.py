"""Measure complete CPU and CUDA fits on this machine; run explicitly."""
import argparse
import statistics
import time

import numpy as np

from . import _calibration as calibration
from ._cuda import cuda_module, fit_cuda
from .api import QuantumPotential, ClusteringResult


def _same_partition(a, b):
    if not np.array_equal(a >= 0, b >= 0):
        return False
    pairs = np.unique(np.column_stack((a, b)), axis=0)
    return len(pairs) == len(np.unique(a)) == len(np.unique(b))


def calibrate(*, sizes=(256, 1024, 4096, 8192), dimensions=(2, 8, 16, 64),
              workers=0, batch_size=4096, repeats=2):
    """Explicitly benchmark FP64 fits and save a local timing profile."""
    from .api import _integer
    workers = _integer(workers, "workers", 0, 256)
    batch_size = _integer(batch_size, "batch_size", 1)
    repeats = _integer(repeats, "repeats", 1, 10)
    sizes = sorted({_integer(n, "size", 2) for n in sizes})
    dimensions = sorted({_integer(d, "dimension", 1) for d in dimensions})
    if not sizes or not dimensions or len(sizes)*len(dimensions) > 128:
        raise ValueError("choose 1 to 128 distinct calibration shapes")
    cp = cuda_module(required=True)
    identity = calibration.fingerprint(cp, workers, batch_size)
    config = (1e-6, 1e-2, 1e-7, 500)
    rows = []
    for n in sizes:
        for d in dimensions:
            rng = np.random.default_rng(42)
            x = np.concatenate((rng.normal(-2, .15, (n//2, d)), rng.normal(2, .15, (n-n//2, d))))
            sigma = .5 * np.sqrt(d)
            row = {"n": n, "d": d, "timings": {}, "errors": {}}
            reference = None
            for backend in ("rust", "fused", "matrix"):
                try:
                    times, batches = [], []
                    for i in range(repeats+1):
                        t = time.perf_counter()
                        p = QuantumPotential(x, sigma, workers=workers)
                        if backend == "rust":
                            raw, batch = p._native.fit(*config), None
                        else:
                            raw, batch = fit_cuda(cp, backend, x, sigma, batch_size, p._native, config)
                            cp.cuda.runtime.deviceSynchronize()
                        result = ClusteringResult._from_raw(raw, d)
                        elapsed = time.perf_counter()-t
                        if not np.all(result.labels >= 0):
                            raise RuntimeError("calibration fit has unresolved observations")
                        if reference is None:
                            reference = result.labels.copy()
                        if not _same_partition(reference, result.labels):
                            raise RuntimeError("calibration partition differs from CPU reference")
                        if i == 0:
                            first = elapsed
                        else:
                            times.append(elapsed)
                            if batch is not None: batches.append(batch)
                    row["timings"][backend] = {"seconds": statistics.median(times),
                        "first_seconds": first, "batch": min(batches) if batches else None}
                except Exception as exc:
                    if backend == "rust":
                        raise
                    # Failed or unsupported GPU cases must not contribute estimates.
                    row["errors"][backend] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            print(f"{n:>7} x {d:<4} " + "  ".join(f"{b}: {v['seconds']:.6g}s" for b,v in row["timings"].items()), flush=True)
            for b, error in row["errors"].items():
                print(f"  {b}: {error}", flush=True)
    if not any(len(r["timings"]) > 1 for r in rows):
        raise RuntimeError("no CUDA calibration case passed; no profile saved")
    path = calibration.save_profile(identity, rows)
    print(f"Calibration saved: {path}", flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[256,1024,4096,8192])
    p.add_argument("--dimensions", nargs="+", type=int, default=[2,8,16,64])
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--repeats", type=int, default=2)
    calibrate(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
