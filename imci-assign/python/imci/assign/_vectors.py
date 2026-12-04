"""Squared-Euclidean candidate graphs and full-domain numerical bounds."""

from dataclasses import dataclass
import math
import operator

import numpy as np

from . import _ints, _normalized_gap, solve_sparse
from ._native import VectorCosts, merge_csr


@dataclass(frozen=True)
class CandidateGraph:
    indptr: np.ndarray
    indices: np.ndarray
    costs: np.ndarray

    @property
    def edges(self):
        return len(self.indices)


@dataclass(frozen=True)
class RoundStatistics:
    edges: int
    objective: float
    restricted_lower_bound: float
    full_lower_bound: float
    multiplier: float
    work: int
    work_allowance: int
    flow_solves: int
    status: str


@dataclass(frozen=True)
class VectorAssignmentResult:
    labels: np.ndarray
    objective: float
    initial_objective: float
    lower_bound: float
    restricted_lower_bound: float
    migration: int
    status: str
    rounds: int
    flow_solves: int
    work: int
    graph: CandidateGraph
    round_history: tuple[RoundStatistics, ...] = ()

    @property
    def normalized_gap(self):
        return _normalized_gap(self.objective, self.lower_bound, self.initial_objective)


def _problem(x, centers, initial, migration_costs, backend, device, tile_pairs):
    x = np.asarray(x, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    old = _ints(initial, "initial")
    a = _ints(migration_costs, "migration_costs")
    if (
        x.ndim != 2 or centers.ndim != 2 or not len(x) or not len(centers)
        or x.shape[1] == 0 or x.shape[1] != centers.shape[1]
        or old.shape != (len(x),) or a.shape != old.shape
        or np.any(old < 0) or np.any(old >= len(centers))
        or np.any(a < 0) or sum(map(int, a)) > 2**53
    ):
        raise ValueError("invalid vector inputs")
    if backend == "cpu":
        model = VectorCosts(x, centers, old.tolist(), a.astype(np.float64).tolist())
    elif backend in ("cuda", "cuda_mixed", "cuda_fused", "cuda_gemm"):
        from ._cuda import CudaVectorCosts
        model = CudaVectorCosts(
            x, centers, old, a, device, tile_pairs,
            precision={"cuda": "fp64", "cuda_mixed": "mixed", "cuda_fused": "fused", "cuda_gemm": "gemm"}[backend],
        )
    else:
        raise ValueError("backend must be 'cpu', 'cuda', 'cuda_mixed', 'cuda_fused' or 'cuda_gemm'")
    return model, old, a, len(centers)


def _workers(value):
    value = operator.index(value)
    if not 0 <= value <= 256:
        raise ValueError("workers must be between 0 and 256")
    return value


def _scan(model, width, potential, multiplier, workers):
    scan = model.scan_arrays if isinstance(model, VectorCosts) else model.scan
    ptr, dst, costs, lower = scan(width, potential.tolist(), multiplier, workers)
    arrays = [np.asarray(ptr, dtype=np.int64), np.asarray(dst, dtype=np.int64),
              np.asarray(costs, dtype=np.float64)]
    for arr in arrays:
        arr.flags.writeable = False
    return CandidateGraph(*arrays), lower


def build_candidates(
    x, centers, initial, *, candidate_count=8, workers=1,
    backend="cpu", device=0, tile_pairs=1_048_576,
):
    """Return exact nearest candidates plus each historical destination.

    Ties are resolved by destination index; each CSR row is sorted by index.
    Distances are squared Euclidean. No dense distance matrix is allocated.
    workers=0 selects the available CPU count. backend='cuda' uses FP64
    distance tiles on the specified device. backend='cuda_mixed' screens in
    FP32 and refines eligible distances in FP64. backend='cuda_fused'
    uses a fused GPU selection and refinement kernel when supported.
    backend='cuda_gemm' screens with FP16 GEMM and FP32 accumulation.
    """
    old = _ints(initial, "initial")
    model, _, _, k = _problem(
        x, centers, old, np.zeros(len(old), dtype=np.int64), backend, device, tile_pairs,
    )
    width = operator.index(candidate_count)
    if not 1 <= width <= k:
        raise ValueError("candidate_count must be between 1 and the number of centers")
    graph, _ = _scan(model, width, np.zeros(k), 0.0, _workers(workers))
    return graph


def _union(a, b):
    ptr, dst, costs = merge_csr(
        a.indptr, a.indices, a.costs, b.indptr, b.indices, b.costs,
    )
    for arr in (ptr, dst, costs):
        arr.flags.writeable = False
    return CandidateGraph(ptr, dst, costs)


def solve_vectors(
    x, centers, initial, migration_costs, capacity, budget, *,
    candidate_count=8, max_rounds=3, gap_target=0.005,
    bisections=24, work_limit=100_000_000, warm_prices=True, workers=1,
    backend="cpu", device=0, tile_pairs=1_048_576, recover_cycles=False,
    transport_tolerance=0.0, multiplier_search="bisection", warm_rounds=False,
    warm_duals=False, staged_rounds=False,
):
    """Solve fixed-center assignment with adaptive sparse candidate expansion.

    Each round prices all centers using the restricted solver's dual witness.
    The returned lower_bound covers the entire supplied center set, whereas
    restricted_lower_bound refers only to the last solved candidate graph.
    Bounds are numerical, not interval certificates. The work limit covers
    native transportation operations across rounds, not distance scans.
    workers controls CPU candidate scans. backend='cuda' accelerates the
    distance and reduced-cost scans only; transportation remains on the CPU.
    backend='cuda_mixed' enables FP32 screening with FP64 refinement;
    backend='cuda_fused' uses fused candidate selection and refinement;
    backend='cuda_gemm' uses FP16 GEMM screening with FP64 refinement.
    recover_cycles enables capacity-preserving incumbent recovery.
    transport_tolerance controls optional early stopping in penalized solves.
    multiplier_search selects bisection or safeguarded secant proposals.
    warm_rounds reuses a feasible incumbent and the preceding multiplier
    when the candidate graph expands. Historical assignments are unchanged.
    warm_duals transfers destination potentials between graphs and rescales
    them when the internal integer cost scale changes.
    staged_rounds reserves work for graph expansion, limiting multiplier
    refinement in nonfinal rounds and retains feasible scaling phases on work
    exhaustion. When combined with secant search, staged rounds also refine
    the multiplier at fixed destination potentials. round_history records
    per-round diagnostics.
    """
    model, old, a, k = _problem(
        x, centers, initial, migration_costs, backend, device, tile_pairs,
    )
    cap = _ints(capacity, "capacity")
    budget = operator.index(budget)
    width = operator.index(candidate_count)
    max_rounds = operator.index(max_rounds)
    work_limit = operator.index(work_limit)
    bisections = operator.index(bisections)
    if gap_target is not None:
        gap_target = float(gap_target)
        if not math.isfinite(gap_target) or not 0 <= gap_target < 1:
            raise ValueError("gap_target must be in [0, 1)")
    if (
        not 1 <= width <= k or not 1 <= max_rounds <= 128
        or not 1 <= work_limit <= 10**12 or not 1 <= bisections <= 128
        or cap.shape != (k,) or np.any(cap < 0)
        or not np.array_equal(np.bincount(old, minlength=k), cap)
        or not 0 <= budget <= 2**53
    ):
        raise ValueError("invalid vector assignment controls")
    workers = _workers(workers)
    graph, lower = _scan(model, width, np.zeros(k), 0.0, workers)
    best = None
    work = solves = 0
    status = "round_limit"
    prior_multiplier = None
    prior_potential = None
    history = []
    finish_current = False
    for round_index in range(1, max_rounds + 1):
        remaining = work_limit-work
        rounds_left = max_rounds-round_index+1
        staged = staged_rounds and rounds_left > 1 and not finish_current
        allowance = max(1, remaining//rounds_left) if staged else remaining
        searches = min(2, bisections) if staged else bisections
        result = solve_sparse(
            graph.indptr, graph.indices, graph.costs, old, a, cap, budget,
            bisections=searches, work_limit=allowance,
            warm_prices=warm_prices, gap_target=gap_target, recover_cycles=recover_cycles,
            transport_tolerance=transport_tolerance, multiplier_search=multiplier_search,
            initial_solution=best.labels if warm_rounds and best is not None else None,
            initial_multiplier=(prior_multiplier if warm_rounds and not (
                staged_rounds and warm_duals and multiplier_search == "secant"
            ) else None),
            initial_potential=prior_potential if warm_duals else None,
            rescale_potentials=warm_duals, save_phases=staged_rounds,
            refine_multiplier=staged_rounds and multiplier_search == "secant",
        )
        prior_multiplier = result.multiplier
        prior_potential = result.dual_potential
        work += result.work
        solves += result.flow_solves
        if best is None or result.objective < best.objective:
            best = result

        candidate, row_bound = _scan(
            model, width, result.dual_potential, result.multiplier, workers,
        )
        bound = float(
            row_bound + result.dual_potential @ cap - result.multiplier*budget
        )
        if not math.isfinite(bound):
            raise ValueError("full-domain bound overflow")
        lower = max(lower, bound)
        history.append(RoundStatistics(
            graph.edges, best.objective, result.lower_bound, lower,
            result.multiplier, result.work, allowance, result.flow_solves, result.status,
        ))
        if lower > best.objective + 1e-8*max(1.0, abs(lower), abs(best.objective)):
            raise RuntimeError("full-domain numerical bound exceeds feasible objective")
        if (gap_target is not None and lower <= best.objective
                and _normalized_gap(best.objective, lower, best.initial_objective) <= gap_target):
            status = "gap_target"
            break
        if work >= work_limit:
            status = "work_limit"
            break
        if round_index == max_rounds:
            break
        expanded = _union(graph, candidate)
        if expanded.edges == graph.edges:
            if staged and result.status != "gap_target":
                # Refine the same graph with the remaining allowance if
                # an intentionally short solve did not expose new edges.
                finish_current = True
                continue
            status = "no_new_edges"
            break
        graph = expanded

    return VectorAssignmentResult(
        best.labels, best.objective, best.initial_objective, lower,
        result.lower_bound, best.migration, status, round_index, solves, work, graph,
        tuple(history),
    )
