# Numerical method

## Constrained assignment

Let $E_i$ denote the admissible destinations of row $i$, $h_i\in E_i$
its historical destination, $a_i\geq 0$ its integer migration weight,
$b_j$ the prescribed occupancy of destination $j$, and $B\geq 0$ the
migration budget. The objective and migration cost of an assignment $z$
are

$$
D(z)=\sum_i d_{i,z_i},\qquad M(z)=\sum_i a_i\,\mathbf{1}_{z_i\ne h_i}.
$$

Minimize $D(z)$ over assignments satisfying $z_i\in E_i$,
$\sum_i\mathbf{1}_{z_i=j}=b_j$ for every $j$, and $M(z)\leq B$.
The historical assignment must satisfy the prescribed occupancies and
be present in the graph; it supplies a feasible incumbent with zero
migration. Destination-dependent migration weights and variable
occupancy limits are not supported. Negative finite assignment costs
are allowed.

For the vector interface, $d_{ij}=\|x_i-c_j\|_2^2$ and the full
domain contains all supplied centers. The sparse interface instead
uses only the explicitly supplied CSR edges.

## Lagrangian relaxation and numerical bounds

For a nonnegative multiplier $\lambda$, define penalized costs

$$
q_{ij}(\lambda)=d_{ij}+\lambda a_i\mathbf{1}_{j\ne h_i}.
$$

Minimizing the penalized objective over assignments satisfying only the
occupancy constraints is a transportation problem. For arbitrary
destination potentials $p_j$, a lower bound on the budget-constrained
objective is

$$
L_E(p,\lambda)=
\sum_i\min_{j\in E_i}(q_{ij}(\lambda)-p_j)
+\sum_j b_jp_j-\lambda B.
$$

Indeed, for any feasible $z$, the row minima are no greater than
$q_{i,z_i}-p_{z_i}$. The occupancy terms cancel on summation, giving
$L_E(p,\lambda)\leq D(z)+\lambda(M(z)-B)\leq D(z)$.
This inequality does not require the potentials to be optimal or the
penalized transportation solve to be exact. It holds in exact arithmetic;
the reported evaluations use floating-point arithmetic and are not
interval-certified bounds.

At $\lambda=0,p=0$, the bound is the sum of independent row minima.
A tighter witness is retained when a subsequent evaluation improves
the bound. A restricted graph bound applies only to assignments using
that graph; it need not be a lower bound for the full vector domain.

## Penalized transportation

The native solver represents the fixed-occupancy problem by a bipartite
residual network with unit row flows and fixed destination supplies.
For each multiplier, subtract the historical penalized cost from every
edge in its row. This translation preserves the minimizing assignment.
The translated costs are converted to signed integer costs using an
adaptive positive scale, retaining integral or suitable dyadic costs
exactly when possible and otherwise rounding.

The Rust implementation uses cost-scaling push–relabel with node
potentials and global potential updates. A residual arc from $u$ to $v$
has reduced cost $c_{uv}+p_u-p_v$. Epsilon-optimality requires every
residual reduced cost to be at least $-\epsilon$. Refinement saturates
negative reduced-cost arcs and discharges excess along admissible arcs;
global updates use shortest-path distances with nonnegative
epsilon-dependent arc lengths. The epsilon scale contracts by a factor
of approximately four per phase. Graph topology and feasible flows
persist between penalized solves.

With $n$ rows and $k$ destinations the integer costs are multiplied by
$2\min(n,k)+1$. A simple residual cycle contains at most
$2\min(n,k)$ arcs. Consequently, a feasible flow with scaled
epsilon-optimality at $\epsilon=1$ cannot have a negative-cost residual
cycle: its cycle cost would be a negative multiple of the cost scale,
but the residual inequalities imply a larger lower bound. This is the
exact integer-cost termination criterion, not a guarantee of
optimality for the original floating-point or budget-constrained problem.
A positive transport tolerance permits earlier termination in original
cost units per residual arc. Numerical bounds are evaluated using the
original costs and converted destination potentials.

The work limit counts native operations, including residual scans and
shortest-path processing. It does not impose a wall-clock deadline or
bound the cost of graph construction, Python operations, or vector
scans. On exhaustion, the native solver restores the previous feasible
flow, or optionally retains the most recent completed feasible
epsilon-scaling phase. The latter need not solve the penalized problem
optimally.

## Multiplier search and coordinate refinement

For strictly positive migration weights, a sufficiently large
multiplier makes the historical edge a row-wise minimizer. An upper
bracket can therefore be obtained from the maximum ratio of historical
cost improvement to migration weight. Zero-weight rows require a
different search: the implementation first solves at zero and, if
necessary, tries increasing multipliers.

Bisection is the default search. The optional safeguarded secant
strategy uses the weighted order statistic of independent-row
improvement ratios for the first proposal and intersections of
penalized objective lines for later proposals. For exact penalized
minimizers, the migration cost is nonincreasing with the multiplier.
Approximate solves and checkpoints need not preserve this property, so
the search is heuristic; the bound inequality above remains independent
of these choices.

For fixed destination potentials define

$$
H_i=d_{i,h_i}-p_{h_i},\qquad
T_i=\min_{j\in E_i}(d_{ij}-p_j).
$$

For $a_i>0$, set $t_i=(H_i-T_i)/a_i\geq0$. The row contribution at
nonnegative $\lambda$ is

$$
\min(H_i,T_i+\lambda a_i).
$$

Including the historical edge in $T_i$ is valid: if it is already a
minimizer, $T_i=H_i$ and the contribution is constant. Rows with zero
migration weight contribute $T_i$ independently of $\lambda$.
The multiplier-dependent part of the bound is concave and piecewise
linear, with slope away from breakpoints

$$
\sum_{i:a_i>0,\ t_i>\lambda}a_i-B.
$$

A maximizer is obtained by sorting the nonnegative breakpoints in
descending order and finding the first cumulative weight strictly
exceeding $B$; if none exists, zero is a maximizer. Tied breakpoints
may admit multiple maximizers. This coordinate update costs
$O(|E|+n\log n)$ time with the implemented sorting procedure, and
requires no transportation solve. The refined bound is recomputed
from the original costs before adoption. The refined multiplier can
also propose a subsequent penalized solve. Maximizing one dual
coordinate does not solve the coupled constrained integer problem.

## Feasible incumbent recovery

A penalized assignment can exceed the migration budget while satisfying
all occupancies. The optional recovery procedure compares it with the
current feasible incumbent. Their changed rows form a balanced
directed multigraph on the destinations: each edge represents one
row's reassignment from its incumbent to its proposed destination.
Decompose this graph into directed cycles. Applying any whole cycle
preserves the occupancy of every destination.

For each cycle, compute changes in original objective and migration
cost. Retain improving cycles with nonpositive migration change
first, then consider improving positive-change cycles in order of
objective change per unit of migration. Accept only cycles consistent
with the remaining budget. This is a feasible recovery heuristic,
not an exact cycle-selection or knapsack optimizer. Incumbent
occupancies, migration and objective are checked after recovery.

## Adaptive vector candidate expansion

The initial scan retains a fixed number of nearest destinations per
row plus the historical destination. CSR rows are sorted by destination
index and duplicate edges are removed; ties in candidate selection are
resolved by destination index. The restricted solver operates on this
graph. After a round, evaluate the reduced costs
$q_{ij}(\lambda)-p_j$ over every supplied center and use the exact
row-minimum expression for the full-domain numerical bound.

The scan also returns the lowest reduced-cost candidates and the
historical edge. A sorted-row union expands the graph without removing
previously retained candidates. The best feasible incumbent and the
best full-domain numerical bound are retained across rounds. Optional
warm starts reuse incumbents and destination potentials, and optional
staging reserves work for subsequent graph expansion and retains
feasible scaling phases. Staged secant search enables multiplier
coordinate refinement. Termination can occur at the gap target,
work limit, round limit or when expansion adds no new edges.

An exhaustive scan evaluates $O(nkd)$ distance arithmetic for feature
dimension $d$, without constructing a dense distance matrix. The CPU
implementation parallelizes rows. The CUDA implementation tiles the
distance computation; the transportation solver remains serial and
CPU-resident. Sparse graph size grows with the union of retained
candidates, and is not bounded by the initial candidate width alone.

## CUDA numerical arithmetic

The FP64 reference computes squared coordinate differences directly
and reduces within a warp. The mixed and fused implementations screen
with FP32 squared distances and a conservative numerical envelope
accounting for input conversion, accumulation and reduced-cost
arithmetic. For a common per-row error allowance $\eta$, any candidate
whose approximate score exceeds the approximate width-th score by
more than $2\eta$ cannot be among the true lowest-width scores if
the allowance holds. All eligible candidates and the historical
destination are refined using FP64 direct distances.

The GEMM path rounds inputs to FP16, explicitly removes FP16 subnormals,
and evaluates squared distances from norms and FP32-accumulated
cuBLAS matrix products. Its norm-based error allowance accounts for
input rounding and cancellation in the norm/dot-product formula.
The eligible set is refined in FP64, with the same stable tie rule.
Unsupported dimensions, range violations and ambiguous or oversized
candidate sets trigger higher-precision GPU fallback instead of
truncating candidates. These error allowances are numerical safeguards,
not formal interval arithmetic. CPU and GPU reduction orders can
differ, and Tensor Core execution is determined by cuBLAS and the
hardware.

## Gap and limitations

If $U$ is the objective of the best feasible incumbent, $L$ a numerical
lower bound on the appropriate domain, and $D_0$ the historical
objective, the normalized gap is

$$
g=\frac{\max(0,U-L)}{D_0-L}.
$$

When the denominator is nonpositive, the implementation returns zero
for zero numerator and infinity otherwise. The ratio measures the
remaining numerical uncertainty relative to upper-bounded achievable
improvement; it is not a relative error against the raw objective.
A positive target can stop search early, and exhaustion may return a
feasible result with a larger gap. Neither multiplier search nor
candidate expansion guarantees integer optimality. Floating-point
rounding, ill-scaled costs and near-ties can affect selection and
bounds. Invalid inputs and detected overflow are reported as errors.

See the [API reference](api.md) for controls and termination statuses,
[validation](validation.md) for measured numerical and performance
results, and [benchmarks](../benchmarks/README.md) for reproducibility.
