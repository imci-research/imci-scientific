"""FP64 CUDA descent, with optional CuPy and shared native finalization."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


_STATUS = np.array(["stationary", "stalled", "max_iter", "nonfinite"])


@dataclass
class Descent:
    endpoints: np.ndarray
    residuals: np.ndarray
    statuses: np.ndarray
    iterations: np.ndarray
    evaluations: np.ndarray


def cuda_module(required):
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("no CUDA device")
    except (ImportError, OSError, RuntimeError) as exc:
        if required:
            raise RuntimeError("CUDA requires CuPy and a working NVIDIA CUDA runtime") from exc
        return None
    return cp


def choose_backend(device, backend, n, d, *, workers=0, batch_size=4096, max_iter=500):
    if device not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be 'cpu', 'cuda' or 'auto'")
    if backend not in ("auto", "fused", "matrix"):
        raise ValueError("backend must be 'auto', 'fused' or 'matrix'")
    if backend != "auto" and device != "cuda":
        raise ValueError("an explicit CUDA backend requires device='cuda'")
    if device == "cpu":
        return "rust", None
    from . import _calibration as cal
    import warnings
    if device == "auto" and not cal.profile_directory().is_dir():
        cal.notify(workers, batch_size)
        return "rust", None
    cp = cuda_module(required=device == "cuda")
    if cp is None:
        cal.notify(workers, batch_size)
        return "rust", None
    rows = cal.load_profile(cp, workers, batch_size)
    if rows is None:
        cal.notify(workers, batch_size)
    if backend != "auto":
        return backend, cp
    if device == "auto" and rows is None:
        return "rust", None
    candidates = ("matrix", "fused") if 1 <= d <= 1024 and n < 2**31 else ("matrix",)
    if max_iter > 1_000_000:
        if device == "cuda":
            raise ValueError("CUDA max_iter must not exceed 1000000")
        candidates = ()
    batches = {}
    for b in candidates:
        try:
            batches[b] = effective_batch(cp, batch_size, n, d, b)
        except MemoryError:
            continue
    if rows is not None:
        allowed = ("rust", *batches) if device == "auto" else tuple(batches)
        scores, outside = cal.estimate(rows, n, d, batches, batch_size, allowed)
        if outside:
            warnings.warn("Workload outside calibration grid; selection uses boundary measurements. "
                          "Extend calibration sizes or dimensions for a more relevant estimate.",
                          RuntimeWarning, stacklevel=2)
        if device == "auto" and n < min(r["n"] for r in rows):
            return "rust", None
        if not any(b in scores for b in batches):
            warnings.warn("No applicable CUDA timing measurements; extend the calibration grid.",
                          RuntimeWarning, stacklevel=2)
        if scores:
            selected = min(scores, key=scores.get)
            return selected, None if selected == "rust" else cp
    if device == "auto":
        return "rust", None
    # Explicit CUDA is never converted into a CPU fit. Without a usable
    # estimate, prefer the general matrix backend if its scratch fits.
    if batches:
        return next(iter(batches)), cp
    raise MemoryError("no eligible CUDA backend for this workload and memory budget")


def effective_batch(cp, requested, n, d, backend):
    """Bound the dominant scratch arrays, leaving room for allocator overhead."""
    free, _ = cp.cuda.runtime.memGetInfo()
    # CuPy's cached blocks are available for reuse. Count only free bytes in
    # the current pool, not live arrays or allocations by other processes.
    pool = cp.get_default_memory_pool()
    available = int(free) + int(pool.free_bytes())
    bytes_per_query = (16 if backend == "fused" else 64) * n + 128 * d + 4096
    resident = (8 if backend == "fused" else 16) * n * d + 8 * n
    budget = min(max(0, available - resident) // 3, 8 * 2**30)
    if budget < bytes_per_query:
        raise MemoryError("insufficient CUDA scratch memory for one query")
    return min(requested, n, max(1, budget // bytes_per_query))


def _collect(rows):
    q, r, s, it, ev = [np.concatenate(a) for a in rows]
    return Descent(q, r, _STATUS[s], it, ev)


class FusedGaussian:
    def __init__(self, cp, centers, sigma, batch):
        self.cp = cp
        self.n, self.d = centers.shape
        if self.n >= 2**31 or not 1 <= self.d <= 1024:
            raise ValueError("fused CUDA supports fewer than 2^31 centers and 1..1024 dimensions")
        self.batch = batch
        self.sigma = sigma
        self.c = cp.asarray(np.ascontiguousarray(centers.T))
        self.module = cp.RawModule(
            code=Path(__file__).with_name("_qc.cu").read_text(),
            options=("--std=c++11", "--fmad=false"),
        )
        self.kernel_eval = self.module.get_function("qc_eval")
        self.kernel_solve = self.module.get_function("qc_solve")
        self.prefix = (self.c, np.int32(self.n), np.int32(self.d), np.float64(1.0 / sigma))
        self.work = None

    def blocks(self, points):
        b = min(self.batch, len(points))
        if self.work is None or self.work.shape[0] < b:
            self.work = self.cp.empty((b, 2, self.n), dtype=self.cp.float64)
        for start in range(0, len(points), b):
            yield self.cp.asarray(np.ascontiguousarray(points[start:start+b]))

    def evaluate(self, points):
        values, gradients = [], []
        if len(points) == 0:
            return np.empty(0), np.empty((0, self.d))
        for x in self.blocks(points):
            v = self.cp.empty(len(x), dtype=self.cp.float64)
            g = self.cp.empty_like(x)
            self.kernel_eval((len(x),), (128,), (*self.prefix, x, v, g, self.work), shared_mem=2*self.d*8)
            values.append(v.get())
            gradients.append(g.get())
        return np.concatenate(values), np.concatenate(gradients)

    def descend(self, starts, tol, max_iter):
        if max_iter > 1_000_000:
            raise ValueError("CUDA max_iter must not exceed 1000000")
        rows = [[], [], [], [], []]
        for x in self.blocks(starts):
            m = len(x)
            q = self.cp.empty_like(x)
            r = self.cp.empty(m, dtype=self.cp.float64)
            s, it, ev = (self.cp.empty(m, dtype=self.cp.int32) for _ in range(3))
            self.kernel_solve((m,), (128,), (*self.prefix, np.float64(self.sigma), x,
                np.float64(tol), np.int32(max_iter), q, r, s, it, ev, self.work),
                shared_mem=3*self.d*8)
            for a, z in zip(rows, (q, r, s, it, ev)):
                a.append(z.get())
        return _collect(rows)


class MatrixGaussian:
    """Blocked FP64 matrix moments. Gradients are in bandwidth units.

    The array namespace is NumPy in arithmetic tests and CuPy in CUDA fits.
    Positions remain in physical coordinates, avoiding a final round trip
    through normalized coordinates after the stopping test.
    """
    def __init__(self, xp, centers, sigma, batch):
        self.xp = xp
        self.n, self.d = centers.shape
        self.sigma = sigma
        self.batch = batch
        # Midrange avoids overflow in the sum of large common coordinates.
        origin = 0.5 * centers.min(axis=0) + 0.5 * centers.max(axis=0)
        self.origin = xp.asarray(origin)
        with np.errstate(over="ignore", invalid="ignore"):
            normalized = (centers - origin) / sigma
        if not np.isfinite(normalized).all():
            raise ValueError("nonfinite normalized centers; use the stable CPU backend")
        self.original = xp.asarray(np.ascontiguousarray(centers))
        self.c = xp.asarray(np.ascontiguousarray(normalized))
        self.c2 = 0.5 * (self.c * self.c).sum(axis=1)

    def moments(self, x, gradient=True):
        xp = self.xp
        q = (x - self.origin) / self.sigma
        # Drop the common squared query norm before exponentiation.
        u = self.c2 - q @ self.c.T
        near = u.argmin(axis=1)
        u -= u[xp.arange(len(u)), near][:, None]
        w = xp.exp(-u)
        w /= w.sum(axis=1, keepdims=True)
        mean = (w * u).sum(axis=1, keepdims=True)
        # Reconstruct the absolute value from a direct physical difference.
        delta = (x - self.original[near]) / self.sigma
        value = 0.5 * (delta * delta).sum(axis=1) + mean[:, 0]
        if not gradient:
            return value
        mu = w @ self.c
        a = w * (u - mean)
        g = q - mu + a @ self.c - a.sum(axis=1, keepdims=True) * mu
        return value, g

    def host(self, a):
        return a if self.xp is np else a.get()

    def evaluate(self, points):
        v, g = [], []
        if len(points) == 0:
            return np.empty(0), np.empty((0, self.d))
        for start in range(0, len(points), self.batch):
            z = self.xp.asarray(np.ascontiguousarray(points[start:start+self.batch]))
            a, b = self.moments(z)
            v.append(self.host(a))
            g.append(self.host(b))
        return np.concatenate(v), np.concatenate(g)

    def solve_block(self, start, tol, max_iter):
        xp = self.xp
        q = start.copy()
        n = len(q)
        status = xp.full(n, 2, dtype=xp.int32)
        its = xp.zeros(n, dtype=xp.int32)
        ev = xp.zeros(n, dtype=xp.int32)
        residual = xp.full(n, xp.nan, dtype=xp.float64)
        step = xp.ones(n, dtype=xp.float64)
        active = xp.arange(n)
        for iteration in range(max_iter + 1):
            if not active.size:
                break
            z = q[active]
            v, g = self.moments(z)
            r2 = (g * g).sum(axis=1)
            r = xp.sqrt(r2)
            residual[active] = r
            its[active] = iteration
            ev[active] += 1
            finite = xp.isfinite(v) & xp.isfinite(r2)
            done = finite & (r <= tol)
            status[active[done]] = 0
            status[active[~finite]] = 3
            if iteration == max_iter:
                break
            pending = finite & ~done
            active = active[pending]
            z, v, g, r2 = z[pending], v[pending], g[pending], r2[pending]
            waiting = xp.arange(len(active))
            accepted = []
            for _ in range(40):
                if not waiting.size:
                    break
                ids = active[waiting]
                a = step[ids]
                old = z[waiting]
                trial = old - (a[:, None] * g[waiting]) * self.sigma
                changed = (trial != old).any(axis=1) & xp.isfinite(trial).all(axis=1)
                # Avoid evaluating identical or nonfinite trials, as on CPU.
                valid = xp.flatnonzero(changed)
                ok = xp.zeros(len(ids), dtype=bool)
                if valid.size:
                    tv = self.moments(trial[valid], gradient=False)
                    ev[ids[valid]] += 1
                    k = waiting[valid]
                    ok[valid] = xp.isfinite(tv) & (tv <= v[k] - 1e-4 * a[valid] * r2[k]) & (tv <= v[k])
                good = ids[ok]
                q[good] = trial[ok]
                step[good] = xp.minimum(a[ok] * 1.5, 16.)
                accepted.append(good)
                step[ids[~ok]] *= 0.5
                waiting = waiting[~ok]
            status[active[waiting]] = 1
            active = xp.concatenate(accepted) if accepted else active[:0]
        return q, residual, status, its, ev

    def descend(self, starts, tol, max_iter):
        if max_iter > 1_000_000:
            raise ValueError("CUDA max_iter must not exceed 1000000")
        rows = [[], [], [], [], []]
        for start in range(0, len(starts), self.batch):
            x = self.xp.asarray(np.ascontiguousarray(starts[start:start+self.batch]))
            for a, z in zip(rows, self.solve_block(x, tol, max_iter)):
                a.append(self.host(z))
        return _collect(rows)


def fit_cuda(cp, backend, x, sigma, requested_batch, native, config):
    batch = effective_batch(cp, requested_batch, *x.shape, backend)
    model = (FusedGaussian if backend == "fused" else MatrixGaussian)(cp, x, sigma, batch)
    r = model.descend(x, config[0], config[3])
    # For every reported stationary endpoint, verify the physical-coordinate
    # residual again using the same evaluator. The independent stable CPU
    # audit of representatives and sampled endpoints belongs in the benchmark.
    ids = np.flatnonzero(r.statuses == "stationary")
    if len(ids):
        values, gradients = model.evaluate(r.endpoints[ids])
        residual = np.linalg.norm(gradients, axis=1)
        r.residuals[ids] = residual
        r.evaluations[ids] += 1
        finite = np.isfinite(values) & np.isfinite(residual)
        r.statuses[ids[~finite]] = "nonfinite"
        r.statuses[ids[finite & (residual > config[0])]] = "stalled"
    raw = native.finalize_external(r.endpoints, r.residuals.tolist(), r.statuses.tolist(),
                                  r.iterations.tolist(), r.evaluations.tolist(), *config)
    # Curvature is checked by native finalization. Independently re-evaluate
    # every accepted representative with the stable native gradient as well.
    if len(raw[1]):
        _, gradients = native.evaluate(np.asarray(raw[1], dtype=np.float64), True)
        residuals = np.linalg.norm(np.asarray(gradients) * sigma, axis=1)
        if np.any(~np.isfinite(residuals) | (residuals > config[0])):
            raise RuntimeError("CUDA cluster representative failed native gradient verification")
    return raw, batch
