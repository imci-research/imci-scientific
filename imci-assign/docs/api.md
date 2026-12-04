# API reference

The public namespace is `imci.assign`. Native implementation classes
and private modules are not part of the stable API.

## Assignment problem

Given costs \(d_{ij}\), historical destinations \(h_i\), nonnegative integer
migration weights \(a_i\), fixed occupancies \(b_j\) and budget \(B\), the
solver minimizes the sum of selected costs, subject to one destination
per row, exactly \(b_j\) rows at each destination, and
\(\sum_i a_i [z_i \ne h_i] \le B\). Historical labels must themselves
satisfy the specified occupancies. Zero-capacity destinations and
zero-weight rows are supported. Destination-dependent migration costs
and variable capacities are outside the interface.

## Functions

- `solve_sparse(indptr, indices, costs, initial, migration_costs, capacity, budget, **options)`:
  sorted unique CSR destination indices, finite float64 costs, integer
  labels, weights, capacities and budget. Every row must contain its
  historical edge. Returns an `AssignmentResult` for the supplied graph.
- `build_candidates(x, centers, initial, *, candidate_count=8, workers=1, backend="cpu", device=0, tile_pairs=1048576)`:
  finite two-dimensional arrays with equal feature dimension. Returns a
  `CandidateGraph` containing the nearest destinations (ties by index)
  plus the historical destination. Set candidate_count no larger than
  the number of centers.
- `solve_vectors(x, centers, initial, migration_costs, capacity, budget, **options)`:
  squared-Euclidean costs, sparse candidate expansion and a numerical
  lower bound over every supplied center. Returns a `VectorAssignmentResult`.

Input integers must fit signed int64. The migration weight sum and
budget must not exceed 2^53. The graph must contain fewer than 2^31
row and destination nodes in total.

## Solver controls

| Control | Sparse default | Vector default | Meaning |
| --- | --- | --- | --- |
| bisections | 24 | 24 | Multiplier refinement iterations (1–128) |
| work_limit | 100000000 | 100000000 | Counted native work, not seconds |
| warm_prices | True | True | Retain dual potentials within transportation solves |
| gap_target | None | 0.005 | Normalized numerical gap; None disables |
| recover_cycles | False | False | Capacity-preserving budgeted recovery |
| transport_tolerance | 0 | 0 | Penalized transport tolerance in original cost units per residual arc |
| multiplier_search | bisection | bisection | bisection or secant |
| initial_solution | None | — | Feasible warm incumbent on the graph |
| initial_multiplier | None | — | Nonnegative finite first multiplier hint |
| initial_potential | None | — | Finite destination potentials, original cost units |
| rescale_potentials | False | — | Rescale warm potentials when integer conversion scale changes |
| save_phases | False | — | Keep last feasible scaling phase on exhaustion |
| refine_multiplier | False | — | Weighted dual-coordinate maximization |
| candidate_count | — | 8 | Nearest destinations retained per scan |
| max_rounds | — | 3 | Graph optimization rounds (1–128) |
| workers | — | 1 | CPU scan workers; zero selects available CPUs |
| backend | — | cpu | cpu, cuda, cuda_mixed, cuda_fused, cuda_gemm |
| device | — | 0 | CUDA device index |
| tile_pairs | — | 1048576 | GPU distance entries per tile |
| warm_rounds | — | False | Carry incumbent and multiplier into expansion |
| warm_duals | — | False | Carry destination potentials into expansion |
| staged_rounds | — | False | Reserve work, retain completed feasible phases; with secant, refine multiplier |

The work limit is 1–10^12. Gap targets lie in [0,1).
A positive transport tolerance and search heuristics can change convergence;
they do not relax capacity or migration constraints. For vector scans the
work limit excludes distance evaluation, graph construction and other
Python processing.

## Results and termination

Both assignment results provide read-only labels, objective,
initial_objective, migration, lower_bound, normalized_gap, status,
flow_solves and work. A sparse result also exposes dual_potential and
multiplier. A vector result exposes restricted_lower_bound, rounds,
graph and round_history. CandidateGraph contains indptr, indices, costs
and the edges property. RoundStatistics records per-round graph size,
objective, restricted and full-domain numerical bounds, multiplier,
work, work_allowance, flow_solves and sparse termination status.

The normalized gap is (U-L)/(D_initial-L), with a nonnegative numerator.
It measures remaining uncertainty relative to upper-bounded improvement,
not relative to the raw objective. Bounds are floating-point numerical
bounds, not interval certificates. A restricted bound cannot be used as
a full-domain bound without pricing the omitted destinations.

Sparse termination statuses are gap_target, work_limit, bracketed,
unconstrained_feasible and multiplier_limit. Vector statuses are
gap_target, work_limit, round_limit and no_new_edges. A status other than
gap_target does not certify target attainment. A retained scaling phase
counts as one returned penalized assignment in flow_solves. The incumbent
always satisfies the supplied capacities and budget; optimality is not
guaranteed.

CUDA accelerates candidate scans only. The transportation optimizer is
CPU-resident and serial. Unsupported mixed-precision tiles fall back
to the higher-precision GPU implementation, not to the CPU.
