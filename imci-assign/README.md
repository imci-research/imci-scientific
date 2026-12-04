# IMCI Assign

Sparse assignment with fixed destination occupancies and a weighted
reassignment budget.

## Installation

Requires CPython 3.10–3.13. Compatible prebuilt wheels do not require Rust.

```sh
python -m pip install imci-assign
```

## Usage

```python
from imci.assign import solve_sparse

result = solve_sparse(
    indptr=[0, 2, 4],
    indices=[0, 1, 0, 1],
    costs=[4., 0., 0., 4.],
    initial=[0, 1],
    migration_costs=[1, 1],
    capacity=[1, 1],
    budget=2,
)
print(result.labels, result.objective, result.lower_bound)
```

The cost graph is supplied in CSR format with sorted, unique destination
indices in each row. Each row has one assignment. Destination occupancies
are exact. The initial assignment must be feasible and present in the graph.
The migration budget counts the sum of integer weights of reassigned rows.

## Vector assignment

```python
from imci.assign import build_candidates, solve_vectors

x = [[0.], [10.]]
centers = [[10.], [0.]]
graph = build_candidates(x, centers, [0, 1], candidate_count=1)
result = solve_vectors(
    x, centers, [0, 1], [1, 1], [1, 1], 2,
    candidate_count=1, max_rounds=3,
)
```

The vector interface uses squared Euclidean distances. A native exhaustive
scan retains the nearest candidates and historical destination of each row
without allocating a dense distance matrix. Subsequent scans use the
restricted solver's dual potentials and migration multiplier to expand
the graph. The returned lower bound covers all supplied centers;
`restricted_lower_bound` refers only to the last solved graph.
The search may terminate before reaching the requested full-domain gap.
For larger vector problems, optional solver controls can preserve
incumbents and dual potentials between graph expansions and distribute
the native work allowance across rounds:

```python
result = solve_vectors(
    x, centers, initial, migration_costs, capacity, budget,
    candidate_count=8, max_rounds=4, gap_target=0.005,
    work_limit=12_000_000_000, transport_tolerance=0.05,
    recover_cycles=True, multiplier_search="secant",
    warm_rounds=True, warm_duals=True, staged_rounds=True,
    workers=0,
)
```

The tolerance is in original cost units; choose it for the scale of the
input distances. Staged secant search also refines the multiplier at
fixed destination potentials. `round_history` records the work and
numerical bounds of each graph-expansion round.
The distance scans take O(N K d) arithmetic per round and are not covered
by the transportation work limit. Both vector functions accept `workers`:
1 (default) is serial, 0 uses available CPU parallelism, and 2–256 select
an explicit worker count. Candidate order and row-minimum accumulation
are independent of worker count. The transportation solver remains serial.

## CUDA

On supported Linux and Windows systems with a compatible NVIDIA driver,
install the optional CUDA 12 dependencies:

```sh
python -m pip install -e '.[cuda12,dev]'
IMCI_REQUIRE_CUDA=1 python -m pytest -q tests/test_cuda.py
```

Select `backend="cuda"` in either vector function. `device` selects the CUDA
device and `tile_pairs` bounds the number of distance entries per row tile
(default 1,048,576; must be at least the number of centers). Inputs are
copied to device memory. The CUDA backend scans all distances and
reduced costs in FP64, with stable candidate selection. Floating-point
reduction order can differ from the CPU implementation. Candidate
graphs and transportation optimization remain on the host. There is no
implicit CPU fallback if CUDA is unavailable.

Select `backend="cuda_mixed"` to screen distances in FP32, then refine
all candidates within a conservative error envelope of the cutoff in
FP64. Historical destinations are always refined. The minimum refined
reduced cost supplies the row contribution to the numerical lower bound.
Ambiguous or out-of-range tiles use the FP64 path. The screen assumes
IEEE arithmetic and is not an interval certificate. The FP64 backend
remains the default CUDA reference.

The `backend="cuda_fused"` uses the same FP32 distance screen,
followed by a row-block kernel for cutoff selection, candidate compaction,
FP64 refinement and final top-k selection. It supports up to 4,096 centers
and 16 nearest candidates in the fused path. Candidate sets above the
workspace limit or other unsupported tiles use the existing mixed or FP64
path; candidates are never truncated to fit the workspace.

The `backend="cuda_gemm"` uses FP16 cuBLAS matrix products
with FP32 accumulation and a norm-based numerical error envelope. All
eligible candidates are refined using the fused FP64 kernel. Inputs beyond
the supported FP16 range use the direct screening path; ambiguous tiles
are recomputed without GEMM. Tensor Core execution depends on the cuBLAS
algorithm selected for the hardware and matrix dimensions.

## Methods and scope

The native backend uses cost-scaling push–relabel with global dual-potential
updates on a bipartite residual network. Graph topology and feasible flow
persist across Lagrangian multiplier solves. Set `warm_prices=False` to reset
dual potentials between solves.

The budget-constrained solver returns a feasible incumbent and a numerical
lower bound on the supplied graph. Integer-rounded penalized costs are used
in the native solver; bounds use the original floating-point costs. Bounds
are not interval certificates. Budget-constrained integer optimality is
not guaranteed. The optional `recover_cycles=True` heuristic decomposes
the difference between a feasible incumbent and an over-budget penalized
assignment into capacity-preserving cycles. Improving cycles are selected
within the available migration budget; the numerical lower bound is
unchanged by recovery. Recovery is not an exact knapsack solver. Use `transport_tolerance`
for optional early termination of penalized transportation solves in
original cost units per residual arc, or `multiplier_search="secant"`
for safeguarded multiplier interpolation. Both options are heuristic;
defaults preserve exact integer-cost transportation and bisection. Negative finite assignment costs are supported.

The work limit counts native optimization operations, including interrupted
solves, but not graph construction or cost updates. An interrupted solve
restores the last completed feasible flow, or, with `save_phases=True`,
the latest completed feasible epsilon-scaling phase. Staged vector
optimization enables phase retention automatically. Status and work counts are
returned with the incumbent. Set `gap_target=0.005` to stop when the
remaining numerical objective gap is at most 0.5% of the upper-bounded
improvement relative to the initial assignment. The sparse solver defaults to no gap-based early stopping;
the vector solver defaults to a target of 0.005. The achieved ratio is available as `result.normalized_gap`.
A work-limit or multiplier-limit status can indicate an unmet target.

## Development

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
python benchmarks/scale.py
python -m pip install ortools
python benchmarks/compare_transport.py
```

Source builds require Rust; copy the toolchain's standard-library notices
before building (see the release procedure).

## Documentation

[API reference](https://github.com/imci-research/imci-scientific/blob/main/imci-assign/docs/api.md) ·
[Numerical methods](https://github.com/imci-research/imci-scientific/blob/main/imci-assign/docs/methods.md) ·
[Validation results](https://github.com/imci-research/imci-scientific/blob/main/imci-assign/docs/validation.md) ·
[Benchmarks](https://github.com/imci-research/imci-scientific/blob/main/imci-assign/benchmarks/README.md) ·
[Release procedure](https://github.com/imci-research/imci-scientific/blob/main/imci-assign/docs/release.md) ·
[Citation](https://github.com/imci-research/imci-scientific/blob/main/imci-assign/CITATION.cff)

## License

Distributed under the [But Not Amazon License, version 1.0](LICENSE)
(`LicenseRef-BNA-1.0`). Third-party dependencies retain their respective licenses.

