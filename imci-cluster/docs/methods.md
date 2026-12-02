# Numerical method

For centers `c_i` with equal weights and common positive bandwidth `sigma`,
let `u_i = ||x-c_i||^2/(2 sigma^2)` and `p_i` be normalized weights proportional
to `exp(-u_i)`. The quantum potential is `V = E_p[u]`, omitting the additive
energy constant. This is the Horn–Gottlieb quantum clustering potential
([Quantum Clustering](https://arxiv.org/abs/physics/0107063)).

With `t_i=(x-c_i)/sigma`, `du_i=u_i-E_p[u]`, and `dt_i=t_i-E_p[t]`,
its gradient with respect to dimensionless coordinates `x/sigma` is
`E_p[t]-E_p[du dt]`. The dimensionless Hessian is
`I+E_p[(du-2) dt dt^T]`. Public `gradient` returns derivatives in input
coordinate units; the solver uses dimensionless derivatives.

Distance differences are evaluated relative to a nearby center rather than
by subtracting large squared distances. The exponent is shifted by the
minimum relative distance. The evaluator stores centers contiguously and
reuses temporary buffers; it does not allocate a query-by-center distance
matrix. Arithmetic overflow or nonfinite results are reported as failures.

## Descent

Start a gradient descent from each observation. The initial step is one in
dimensionless units. Backtracking halves the step at most 40 times until the
Armijo sufficient decrease condition holds with coefficient 1e-4. Accepted
steps grow by a factor of 1.5, capped at 16. The solver stops when the
norm of the dimensionless gradient is at most `grad_tol`, on exhaustion of
`max_iter`, or when no acceptable representable step is found. Line searches
calculate values only. Small residuals do not guarantee proximity to an
isolated stationary point, especially near degeneracies.

## Assignment

Group gradient-qualified endpoints using connected components of a proximity
graph with Euclidean distance at most `merge_tol * sigma`. Grouping is
transitive; a component need not have diameter below the tolerance. The
representative is the endpoint with smallest residual, breaking ties by input
index. A representative is retained only if its dimensionless Hessian has
smallest eigenvalue greater than `curvature_tol`. This is a numerical
curvature test, not a certificate. Only the representative is classified;
other endpoints in its component receive the component's status. Nearby
distinct stationary points may be merged; small gradients and the grouping
rule do not establish that all observations reached the same basin.

Assigned groups are numbered by the smallest input index in each component.
Outcomes include endpoint, residual, iteration count and evaluation count.
Evaluation counts include curvature checks at selected representatives.
Unassigned observations receive label -1. Statuses distinguish `assigned`,
`nonminimum`, `degenerate`, `curvature_failure`, `max_iter`, `stalled` and
`nonfinite`. A missing residual is represented by NaN.

Prediction descends in the training potential and assigns an endpoint only
if it lies within the merge tolerance of exactly one known representative.
The status is `matched`, `ambiguous`, `unknown_minimum`, or a numerical
failure or curvature status. An unmatched endpoint is curvature-checked;
matched endpoints are not independently curvature-certified. A transitive
training component may contain endpoints farther than the tolerance from
its representative. Consequently, prediction is not guaranteed to reproduce
training labels in such components. Prediction does not add new clusters.

## Complexity

A value or gradient evaluation costs O(Nd) for N centers and d coordinates.
A full descent from each of N observations is quadratic in N per iteration.
The implementation uses O(Nd) model storage plus O(N+d) temporary workspace
per active chunk, O(d^2) for curvature matrices, and O(Nd) output storage.
Grouping can cost O(N^2 d) in the worst case. The Hessian calculation costs
O(Nd^2) per representative and its symmetric eigendecomposition O(d^3).

Each fitted model reuses its native execution pool; worker count zero uses
Rayon's shared pool. The serial cutoff is a heuristic. Parallel work is
partitioned across independent descents, with deterministic output order.

CUDA fitting uses either a fused FP64 kernel or batched matrix operations.
Endpoint grouping and curvature tests remain native CPU operations. No
approximate neighbor truncation or automatic bandwidth selection is
implemented.

## Sampled bandwidth intervals

For independently computed partitions at increasing bandwidths, a sampled
interval is eligible when every partition has complete assignment coverage,
the same admissible cluster count, and every pair has adjusted Rand index
at least the specified threshold. Inclusion-maximal intervals of at least
two samples are returned in decreasing logarithmic bandwidth span. Adjacent
membership links record intersection sizes, source and target fractions,
and Jaccard similarity. Unresolved labels contribute to transition
statistics as a separate group. No assumption of nested cluster structure
or stability between sampled bandwidths is made.
