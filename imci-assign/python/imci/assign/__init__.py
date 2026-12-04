"""Sparse fixed-capacity assignment with a weighted migration budget."""
from dataclasses import dataclass
import operator
import numpy as np
from ._native import TransportGraph

__all__ = ["AssignmentResult", "solve_sparse"]

@dataclass(frozen=True)
class AssignmentResult:
    labels: np.ndarray
    objective: float
    migration: int
    lower_bound: float
    status: str
    flow_solves: int
    work: int

def _ints(value, name):
    v = np.asarray(value)
    if v.ndim != 1 or v.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if v.dtype.kind == "u" and np.any(v > np.iinfo(np.int64).max):
        raise ValueError(f"{name} exceeds int64")
    return v.astype(np.int64, copy=True)

def solve_sparse(indptr, indices, costs, initial, migration_costs, capacity,
                 budget, *, bisections=24, work_limit=100_000_000, warm_prices=True):
    """Minimize costs over CSR edges subject to exact occupancies and a budget.

    The initial assignment must be feasible and present in the graph. Bounds
    apply only to supplied edges. Floating-point bounds are numerical.
    Set warm_prices=False to reuse flow but reset dual prices between solves.
    """
    ptr = _ints(indptr, "indptr")
    dst = _ints(indices, "indices")
    old = _ints(initial, "initial")
    a = _ints(migration_costs, "migration_costs")
    cap = _ints(capacity, "capacity")
    d = np.asarray(costs, dtype=np.float64)
    budget = operator.index(budget)
    bisections = operator.index(bisections)
    work_limit = operator.index(work_limit)
    n, k = len(old), len(cap)
    if (not n or not k or n+k > 2**31-1 or len(ptr) != n+1 or
        ptr[0] != 0 or ptr[-1] != len(dst) or np.any(ptr[1:] <= ptr[:-1]) or
        d.shape != dst.shape or not np.isfinite(d).all() or
        a.shape != old.shape or np.any(a < 0) or np.any(cap < 0) or
        np.any(old < 0) or np.any(old >= k) or np.any(dst < 0) or np.any(dst >= k) or
        sum(map(int, a)) > 2**53 or not 0 <= budget <= 2**53 or
        not 1 <= bisections <= 128 or not 1 <= work_limit <= 10**12):
        raise ValueError("invalid graph or solver controls")
    if not np.array_equal(np.bincount(old, minlength=k), cap):
        raise ValueError("initial assignment does not satisfy capacities")
    rows = np.repeat(np.arange(n), np.diff(ptr))
    same_row = rows[1:] == rows[:-1]
    if np.any((dst[1:] <= dst[:-1]) & same_row):
        raise ValueError("destinations must be sorted and unique within each row")
    orig = dst == old[rows]
    if np.count_nonzero(orig) != n:
        raise ValueError("initial edge missing")
    r = a[rows] * (~orig)
    edge_ids = np.flatnonzero(orig)
    best = old.copy()
    upper = float(d[edge_ids].sum())
    lower = float(np.minimum.reduceat(d, ptr[:-1]).sum())
    if not np.isfinite([upper, lower]).all():
        raise ValueError("objective overflow")
    migration = 0
    graph = TransportGraph(ptr.tolist(), dst.tolist(), old.tolist(), k)
    solves = work = 0
    status = "multiplier_limit"
    def run(lam):
        nonlocal best, upper, lower, migration, solves, work
        q = d + lam*r
        if not np.isfinite(q).all():
            raise ValueError("penalized cost overflow")
        scale = min(1e6, 9e11/max(1., float(np.max(np.abs(q)))))
        if work >= work_limit:
            raise RuntimeError("work limit")
        z, v, used = graph.solve(np.rint(q*scale).astype(np.int64).tolist(),
                                 work_limit-work, warm_prices)
        work += used
        if z is None:
            raise RuntimeError("work limit")
        solves += 1
        z = np.asarray(z, dtype=np.int64)
        if not np.array_equal(np.bincount(z, minlength=k), cap):
            raise RuntimeError("native capacity invariant failed")
        selected = dst == z[rows]
        if np.count_nonzero(selected) != n:
            raise RuntimeError("native assignment invariant failed")
        obj = float(d[selected].sum())
        m = int(a[z != old].sum())
        if m <= budget and obj < upper:
            best, upper, migration = z.copy(), obj, m
        prices = np.asarray(v)/scale
        terms = np.minimum.reduceat(q-prices[dst], ptr[:-1])
        bound = float(terms.sum() + prices @ cap - lam*budget)
        if not np.isfinite(bound):
            raise ValueError("bound overflow")
        lower = max(lower, bound)
        return m
    try:
        if run(0.) <= budget:
            status = "unconstrained_feasible"
        else:
            lo, hi = 0., 1.
            for _ in range(64):
                if run(hi) <= budget:
                    break
                lo, hi = hi, hi*2
            else:
                hi = None
            if hi is not None:
                for _ in range(bisections):
                    mid = (lo+hi)/2
                    if run(mid) > budget:
                        lo = mid
                    else:
                        hi = mid
                status = "bracketed"
    except RuntimeError as exc:
        if str(exc) != "work limit":
            raise
        status = "work_limit"
    if lower > upper + 1e-8*max(1., abs(upper), abs(lower)):
        raise RuntimeError("numerical bound exceeds feasible objective")
    best.flags.writeable = False
    return AssignmentResult(best, upper, migration, lower, status, solves, work)
