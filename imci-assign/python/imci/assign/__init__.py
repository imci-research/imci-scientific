"""Sparse fixed-capacity assignment with a weighted migration budget."""

from dataclasses import dataclass, field
import math
import operator

import numpy as np

from ._native import TransportGraph, recover_cycles as _recover_cycles

__all__ = ["AssignmentResult", "CandidateGraph", "VectorAssignmentResult",
           "build_candidates", "solve_sparse", "solve_vectors"]


@dataclass(frozen=True)
class AssignmentResult:
    labels: np.ndarray
    objective: float
    migration: int
    lower_bound: float
    status: str
    flow_solves: int
    work: int
    initial_objective: float
    dual_potential: np.ndarray = field(repr=False, compare=False)
    multiplier: float

    @property
    def normalized_gap(self):
        """Remaining objective gap relative to upper-bounded improvement."""
        return _normalized_gap(self.objective, self.lower_bound, self.initial_objective)


def _normalized_gap(upper, lower, initial):
    width = max(0.0, upper - lower)
    improvement = initial - lower
    if improvement <= 0.0:
        return 0.0 if width == 0.0 else math.inf
    return width / improvement


class _GapReached(Exception):
    pass


def _ints(value, name):
    v = np.asarray(value)
    if v.ndim != 1 or v.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a one-dimensional integer array")
    if v.dtype.kind == "u" and np.any(v > np.iinfo(np.int64).max):
        raise ValueError(f"{name} exceeds int64")
    return v.astype(np.int64, copy=True)


def _integer_costs(q, rows, historical_edges, multiplier):
    # Row translations leave the assignment objective unchanged up to a constant.
    centered = q - q[historical_edges][rows]
    if not np.isfinite(centered).all():
        raise ValueError("centered cost overflow")
    maximum = float(np.max(np.abs(centered)))
    cap = min(1e6, 9e11 / max(1.0, maximum))
    denominator = multiplier.as_integer_ratio()[1]
    # Avoid an artificial 10^6 cost range on integral or dyadic inputs.
    for scale in (1.0, float(min(denominator, 2**53))):
        if scale <= cap:
            scaled = centered * scale
            if np.array_equal(scaled, np.rint(scaled)):
                return scaled.astype(np.int64), scale
    return np.rint(centered * cap).astype(np.int64), cap


def _dual_threshold(d, dst, ptr, historical_edges, weights, budget, potential):
    """Maximize the row-relaxed Lagrangian over nonnegative multipliers.

    With destination potentials fixed, a row changes from its cheapest
    alternative to its historical edge at one weighted cost breakpoint.
    Zero-weight rows contribute a constant to the multiplier objective.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        adjusted = d - potential[dst]
        if not np.isfinite(adjusted).all():
            return None
        historical = adjusted[historical_edges]
        minimum = np.minimum.reduceat(adjusted, ptr[:-1])
        positive = weights > 0
        gains = (historical[positive]-minimum[positive])/weights[positive]
    if not np.isfinite(gains).all():
        return None
    if not len(gains):
        return 0.0
    order = np.argsort(-gains, kind="stable")
    cumulative = np.cumsum(weights[positive][order], dtype=np.int64)
    j = int(np.searchsorted(cumulative, budget, side="right"))
    return max(0.0, float(gains[order[j]])) if j < len(order) else 0.0


def solve_sparse(
    indptr, indices, costs, initial, migration_costs, capacity, budget,
    *, bisections=24, work_limit=100_000_000, warm_prices=True,
    gap_target=None, recover_cycles=False, transport_tolerance=0.0,
    multiplier_search="bisection", initial_solution=None, initial_multiplier=None,
    initial_potential=None, rescale_potentials=False, save_phases=False,
    refine_multiplier=False,
):
    """Minimize costs over CSR edges subject to exact occupancies and a budget.

    The initial assignment must be feasible and present in the graph. Bounds
    apply only to supplied edges. Floating-point bounds are numerical.
    Set warm_prices=False to reset dual potentials between transport solves.
    Set gap_target to a fraction in [0, 1) to stop when the numerical
    gap (U-L)/(D_initial-L) meets the target. None disables early stopping.
    Set recover_cycles=True to try improving capacity-preserving cycles
    from over-budget penalized assignments. Recovery is a heuristic.
    A positive transport_tolerance permits earlier epsilon-scaling termination
    in the penalized solver, in original cost units per residual arc. The
    computed numerical lower bound still uses the original costs. The
    multiplier search is heuristic for inexact penalized solves.
    multiplier_search='secant' uses an independent-row initial estimate
    and safeguarded intersections of penalized objective lines.
    initial_solution optionally supplies a feasible incumbent on the graph;
    initial_multiplier supplies a first search proposal. Neither changes
    the historical assignment, migration costs or initial objective.
    initial_potential supplies destination potentials in original cost units.
    rescale_potentials transfers potentials when integer cost scales change.
    save_phases retains the last feasible scaling phase on work exhaustion.
    flow_solves counts returned penalized assignments, including a retained phase.
    refine_multiplier maximizes the row-relaxed dual over the migration
    multiplier at fixed destination potentials, and uses the resulting
    multiplier as a safeguarded search proposal. No transport is needed
    for this dual update.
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
    if gap_target is not None:
        gap_target = float(gap_target)
        if not math.isfinite(gap_target) or not 0 <= gap_target < 1:
            raise ValueError("gap_target must be in [0, 1)")
    if multiplier_search not in ("bisection", "secant"):
        raise ValueError("invalid multiplier_search")
    transport_tolerance = float(transport_tolerance)
    if not math.isfinite(transport_tolerance) or transport_tolerance < 0:
        raise ValueError("transport_tolerance must be finite and nonnegative")
    n, k = len(old), len(cap)
    total_migration = sum(map(int, a))
    if (
        not n or not k or n + k > 2**31 - 1 or len(ptr) != n + 1
        or ptr[0] != 0 or ptr[-1] != len(dst)
        or np.any(ptr[1:] <= ptr[:-1])
        or d.shape != dst.shape or not np.isfinite(d).all()
        or a.shape != old.shape or np.any(a < 0) or np.any(cap < 0)
        or np.any(old < 0) or np.any(old >= k)
        or np.any(dst < 0) or np.any(dst >= k)
        or total_migration > 2**53 or not 0 <= budget <= 2**53
        or not 1 <= bisections <= 128 or not 1 <= work_limit <= 10**12
    ):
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
    best_costs = d[edge_ids].copy()
    upper = float(best_costs.sum())
    initial_objective = upper
    lower = float(np.minimum.reduceat(d, ptr[:-1]).sum())
    dual_potential = np.zeros(k, dtype=np.float64)
    multiplier = 0.0
    if not np.isfinite([upper, lower]).all():
        raise ValueError("objective overflow")

    migration = 0
    if initial_multiplier is not None:
        initial_multiplier = float(initial_multiplier)
        if not math.isfinite(initial_multiplier) or initial_multiplier < 0:
            raise ValueError("initial_multiplier must be finite and nonnegative")
    if initial_solution is not None:
        start = _ints(initial_solution, "initial_solution")
        if (start.shape != old.shape or np.any(start < 0) or np.any(start >= k)
                or not np.array_equal(np.bincount(start, minlength=k), cap)):
            raise ValueError("initial_solution has invalid occupancies")
        start_migration = int(a[start != old].sum())
        selected = dst == start[rows]
        if start_migration > budget or np.count_nonzero(selected) != n:
            raise ValueError("initial_solution is infeasible on the graph")
        start_costs = d[selected]
        start_objective = float(start_costs.sum())
        if not math.isfinite(start_objective):
            raise ValueError("initial_solution objective overflow")
        if start_objective < upper:
            best, best_costs, upper, migration = start, start_costs, start_objective, start_migration
    if initial_potential is not None:
        initial_potential = np.asarray(initial_potential, dtype=np.float64)
        if initial_potential.shape != (k,) or not np.isfinite(initial_potential).all():
            raise ValueError("initial_potential must contain finite destination potentials")
    previous_potential = initial_potential
    previous_scale = None
    graph = TransportGraph.from_arrays(ptr, dst, best, k)
    solves = work = 0
    status = "multiplier_limit"
    samples = {}
    last_proposal = None

    def run(lam):
        nonlocal best, best_costs, upper, lower, migration, solves, work, dual_potential, multiplier
        nonlocal previous_potential, previous_scale, last_proposal
        q = d + lam * r
        if not np.isfinite(q).all():
            raise ValueError("penalized cost overflow")
        integer_cost, scale = _integer_costs(q, rows, edge_ids, lam)
        if work >= work_limit:
            raise RuntimeError("work limit")
        seed = None
        if previous_potential is not None and (
            previous_scale is None or (rescale_potentials and warm_prices and scale != previous_scale)
        ):
            scaled = (previous_potential-previous_potential[0])*scale
            # A poorly scaled hint is optional; fall back to cold potentials
            # rather than making an otherwise feasible solve fail.
            if np.isfinite(scaled).all() and np.max(np.abs(scaled)) <= 2.0**90:
                seed = scaled.tolist()
        z, v, used = graph.solve_array(
            integer_cost, work_limit - work, warm_prices,
            min(1e12, transport_tolerance * scale), seed, save_phases,
        )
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
        selected_costs = d[selected]
        obj = float(selected_costs.sum())
        m = int(a[z != old].sum())
        if multiplier_search == "secant":
            samples[lam] = (obj, m)
        if m <= budget and obj < upper:
            best, upper, migration = z.copy(), obj, m
            best_costs = selected_costs
        elif recover_cycles and m > budget:
            delta = selected_costs - best_costs
            if np.isfinite(delta).all():
                recovered = np.asarray(_recover_cycles(
                    best.tolist(), z.tolist(), old.tolist(), a.tolist(),
                    delta.tolist(), k, budget,
                ), dtype=np.int64)
                if not np.array_equal(recovered, best):
                    recovered_costs = np.where(recovered == best, best_costs, selected_costs)
                    recovered_objective = float(recovered_costs.sum())
                    recovered_migration = int(a[recovered != old].sum())
                    if (not np.array_equal(np.bincount(recovered, minlength=k), cap)
                            or recovered_migration > budget
                            or np.any((recovered != best) & (recovered != z))):
                        raise RuntimeError("cycle recovery invariant failed")
                    if recovered_objective < upper:
                        best, upper, migration = recovered, recovered_objective, recovered_migration
                        best_costs = recovered_costs
        potential = np.asarray(v) / scale
        previous_potential, previous_scale = potential, scale
        terms = np.minimum.reduceat(q - potential[dst], ptr[:-1])
        bound = float(terms.sum() + potential @ cap - lam * budget)
        if not np.isfinite(bound):
            raise ValueError("bound overflow")
        if bound > lower:
            lower = bound
            dual_potential, multiplier = potential.copy(), lam
        if refine_multiplier:
            last_proposal = _dual_threshold(d, dst, ptr, edge_ids, a, budget, potential)
            if last_proposal is not None and last_proposal != lam:
                # Re-evaluate the witness on the original costs, using the
                # same expression as the ordinary numerical lower bound.
                with np.errstate(over="ignore", invalid="ignore"):
                    refined_terms = np.minimum.reduceat(
                        d + last_proposal*r - potential[dst], ptr[:-1],
                    )
                    refined = float(refined_terms.sum() + potential @ cap - last_proposal*budget)
                if math.isfinite(refined) and refined > lower:
                    lower = refined
                    dual_potential, multiplier = potential.copy(), last_proposal
        if (gap_target is not None and lower <= upper
                and _normalized_gap(upper, lower, initial_objective) <= gap_target):
            raise _GapReached
        if save_phases and work >= work_limit:
            raise RuntimeError("work limit")
        return m

    def bisect(lo, hi, first=None):
        for iteration in range(bisections):
            span = hi-lo
            mid = lo + span/2
            if multiplier_search == "secant":
                proposal = first if iteration == 0 else None
                if lo in samples and hi in samples:
                    dl, ml = samples[lo]
                    dh, mh = samples[hi]
                    if ml > budget >= mh:
                        proposal = (dh-dl)/(ml-mh)
                # The intersection is only a proposal, particularly for
                # inexact penalized solves. Enforce bracket contraction.
                guard = 0.0 if iteration == 0 else 0.05*span
                if (proposal is not None and math.isfinite(proposal)
                        and lo+guard < proposal < hi-guard):
                    mid = proposal
            if (refine_multiplier and iteration > 0 and iteration % 4 != 3
                    and last_proposal is not None
                    and lo+0.0001*span < last_proposal < hi-0.0001*span):
                mid = last_proposal
            if iteration == 0 and initial_multiplier is not None and lo < initial_multiplier < hi:
                mid = initial_multiplier
            if mid == lo or mid == hi:
                break
            if run(mid) > budget:
                lo = mid
            else:
                hi = mid
        return lo

    try:
        # Positive migration costs permit an explicit feasible multiplier:
        # at lambda >= max((d_old-d_new)/a), old is row-wise optimal.
        if budget < total_migration and np.all(a > 0) and np.any(~orig):
            ratios = (d[edge_ids][rows[~orig]] - d[~orig]) / r[~orig]
            hi = max(1.0, float(np.max(ratios)))
            if not math.isfinite(hi):
                raise ValueError("multiplier overflow")
            # A power-of-two bracket preserves dyadic multiplier precision.
            _, exp = math.frexp(hi)
            if exp < 1024:
                hi = math.ldexp(1.0, exp)
            first = None
            if multiplier_search == "secant":
                # Ignoring occupancies, each row moves when lambda is below
                # its best improvement per unit of migration weight.
                gains = (d[edge_ids]-np.minimum.reduceat(d, ptr[:-1]))/a
                order = np.argsort(-gains, kind="stable")
                cumulative = np.cumsum(a[order], dtype=np.int64)
                j = int(np.searchsorted(cumulative, budget, side="right"))
                if j < n:
                    first = float(gains[order[j]])
                samples[hi] = (initial_objective, 0)
                del gains, order, cumulative
                if refine_multiplier and initial_potential is not None:
                    estimate = _dual_threshold(d, dst, ptr, edge_ids, a, budget, initial_potential)
                    if estimate is not None and 0 < estimate < hi:
                        first = estimate
            lo = bisect(0.0, hi, first)
            if lo == 0.0:
                status = (
                    "unconstrained_feasible" if run(0.0) <= budget
                    else "multiplier_limit"
                )
            else:
                status = "bracketed"
        elif run(0.0) <= budget:
            status = "unconstrained_feasible"
        else:
            lo, hi = 0.0, 1.0
            for _ in range(64):
                if run(hi) <= budget:
                    bisect(lo, hi)
                    status = "bracketed"
                    break
                lo, hi = hi, hi * 2
    except _GapReached:
        status = "gap_target"
    except RuntimeError as exc:
        if str(exc) != "work limit":
            raise
        status = "work_limit"

    if lower > upper + 1e-8 * max(1.0, abs(upper), abs(lower)):
        raise RuntimeError("numerical bound exceeds feasible objective")
    best.flags.writeable = False
    dual_potential.flags.writeable = False
    return AssignmentResult(
        best, upper, migration, lower, status, solves, work, initial_objective,
        dual_potential, multiplier,
    )


from ._vectors import CandidateGraph, VectorAssignmentResult, build_candidates, solve_vectors
