# Benchmarks

Both scripts use seeded synthetic cyclic candidate graphs. Every row has five
distinct destinations including its initial destination. Initial occupancies
are preserved. Integer assignment costs are sampled uniformly from 0 to 999
and migration weights from 1 to 9.

`scale.py` measures end-to-end budgeted assignment, including graph
construction, multiplier search and bound evaluation, with and without
dual-potential warm starts. The budget is 20% of the total migration weight.
The normalized gap is (U-L)/(D_initial-L), where U is the incumbent
objective and L is the numerical lower bound. A zero denominator and zero
gap give zero. The development acceptance
gate requires at least one completed transportation solve and a gap of at
most 0.01. The work allowance is explicit in the CSV; the default is 300
million operations. CI uses 3 billion for the budgeted benchmark. The optional
`--gap-target` adds a third warm-start run with early stopping, using the
same instances and work allowance.

`compare_transport.py` compares exact integer transportation objectives
without a migration budget, including graph construction and result
extraction. OR-Tools is an optional benchmark dependency. Its timings are
not directly comparable with the budgeted solver's timings.

These fixtures do not characterize performance on arbitrary graphs or
real-world vector distributions.

`vectors.py` compares candidate scans using 1, 2 and 4 workers on identical
seeded embeddings, with exact array agreement checked against the serial
scan. It includes a 100,000-vector, 128-dimensional fixture. Timings include
input conversion and candidate transfer to Python. The 4,096-vector
assignment fixture also measures end-to-end optimization.

## CUDA

`benchmark_cuda.py` measures FP64 candidate generation, including host-to-device input
conversion and CSR output. It excludes initial kernel compilation and uses
an independent CPU reference on the first 2,048 queries. Optional
`--cpu-full` measures complete CPU scans; `--faiss` and `--cuvs` compare
flat FP32 nearest-neighbor searches if independently installed. Those
baselines exclude index construction, do not compute historical edges or
full-domain dual bounds, and cuVS uses device-resident queries. Report
these as different workloads, not like-for-like end-to-end speedups.
The script also checks feasibility of a small GPU-assisted assignment.

```sh
python benchmarks/benchmark_cuda.py --cpu-full --output cuda-100k.json
python benchmarks/benchmark_cuda.py --n 1000000 --k 4096 --dim 128 --output cuda-1m.json
```

Add `--mixed --full-agreement` to compare FP32 screening plus FP64
refinement with the FP64 reference, checking every retained edge and cost.
The screening path is experimental; its timing includes candidate refinement
and host sorting. It does not replace the standalone FP64 path.

Add `--fused` to benchmark the fused row-selection backend. For direct
comparison use `--mixed --fused --full-agreement`; `--warmups` controls
untimed full-tile warm-up scans (default two). The FP64 reference remains
unchanged. Benchmark timings include all fallbacks and host CSR assembly.

Add `--gemm` to compare FP16 GEMM screening with the direct fused backend.
Use `--fused --gemm --full-agreement` to verify every candidate against
FP64. GEMM timing includes input conversion and fallback scans.


### CUDA scan profiling

```sh
python benchmarks/profile_cuda.py --n 1000000 --k 4096 --dim 128 \
    --tile-pairs 262144 1048576 4194304 --width 8 \
    --backend fused gemm --output cuda-profile.json
```

The benchmark separates model setup from ordinary scans and compares all
CSR arrays and the full-domain row-minimum sum to an FP64 reference.
A separate diagnostic scan synchronizes the current CUDA stream between
stages. Its timings include synchronization and Python overhead; they are
not kernel-only timings and should not be used as throughput measurements.
Selection and refinement are timed together because they share a kernel.
Fallback includes all recomputation and transfers for affected tiles.
Telemetry counts attempted screening pairs, eligible and refined pairs,
failed rows, and rows recomputed by tile fallback. FP64 and mixed
refinement counters include fallback work. Missing counters denote zero.
Pool memory figures are retained and live CuPy allocations after the scan,
not peak memory or total device usage. Use `--distribution clustered` for
a near-centroid fixture and `--reduced-costs` for nonzero dual potentials
and migration penalties.


### Budget-constrained reference and scaling

`compare_budgeted.py` compares the same sparse graph, exact occupancies,
integer costs and weighted migration constraint with OR-Tools CP-SAT.
It records model construction and solver time separately, along with
incumbents, numerical lower bounds, termination status and a shared
normalized gap. CP-SAT receives the historical assignment as a hint and
has an explicit time allowance. A time-limited feasible result is not
reported as an optimum. The dispersed fixture uses odd modular strides
on power-of-two destination counts; it is synthetic rather than a
real-world embedding distribution.

```sh
python benchmarks/compare_budgeted.py --output budgeted.json
python benchmarks/compare_budgeted.py --large --work-limit 12000000000 \
    --output large-budgeted.json
```

The large cases contain 100,000 and one million rows with nine supplied
edges per row, including the historical edge. They test the assignment
solver, not vector distance generation. These runs are diagnostic: a
feasible work-limited result may have an unmet quality target. No CP-SAT
comparison is attempted at these scales in this benchmark.


### Sparse graph expansion

`compare_csr.py` compares the native sorted-row union against the former
NumPy global sort on two nine-edge-per-row graphs. Four destinations
differ between their rows; duplicate edges preserve the first graph's
cost. All CSR arrays must agree exactly. Timings include output allocation
but exclude input construction. Three alternating-order repetitions are
used by default.

```sh
python benchmarks/compare_csr.py --rows 100000 1000000 --output csr.json
```


### Penalized transportation precision

A positive `transport_tolerance` permits epsilon scaling to stop before
the exact integer-cost phase. The tolerance is expressed in original
assignment-cost units per residual arc (before internal integer scaling).
Feasible occupancies are maintained, and the budgeted solver continues to
evaluate numerical lower bounds using original floating-point costs.
Inexact penalized solutions can affect multiplier-search monotonicity;
the tolerance is not a guarantee of the final budgeted objective gap.
The default remains zero. For comparison with the exact-transport baseline:

```sh
python benchmarks/compare_budgeted.py --tolerance 0 0.5 1.0
python benchmarks/compare_budgeted.py --large --tolerance 0.5 1.0 \
    --work-limit 12000000000
```


### Multiplier search

The default multiplier search uses bisection. The optional secant search
initializes from a weighted threshold of independent-row improvement
ratios when all migration weights are positive. Subsequent proposals use
intersections of penalized objective lines from the two bracket endpoints,
with an interior safeguard and midpoint fallback. These are search
heuristics, not certificates; numerical lower bounds are computed
independently of the search strategy.

```sh
python benchmarks/compare_budgeted.py --tolerance 0 1.0 --search bisection secant
python benchmarks/compare_budgeted.py --large --tolerance 1.0 \
    --search bisection secant --work-limit 12000000000
```


### End-to-end vector reassignment

`vector_reassignment.py` times the complete public `solve_vectors`
interface, including distance generation, sparse graph expansion,
transportation solves and full-domain numerical bounds. The synthetic
fixture generates embeddings around deployed centers, perturbs the
centers and optimizes reassignment with fixed historical occupancies
and weighted migration budgets. The fixture is deterministic; its
migration weights and centroid drift are simulated.

```sh
python benchmarks/vector_reassignment.py --n 100000 --k 1024 --dim 32
python benchmarks/vector_reassignment.py --n 1000000 --k 4096 --dim 32
```

The public-data fixture uses scikit-learn's bundled UCI optical
recognition of handwritten digits data (1,797 samples, 64 features).
K-means is fitted to a seeded quarter of the observations; deployed
assignments are obtained for all observations, then each center is
updated to the mean of its assigned records. Historical occupancies
remain fixed and unit migration weights count reassigned records.
This is a simulated centroid update on real measurements, not a
production recommender-system experiment. The unconstrained nearest
assignment is reported separately, including occupancy deviations.

```sh
python -m pip install scikit-learn
python benchmarks/vector_reassignment.py --dataset digits --budget 0.01 0.05 0.2 --tolerance 0
```

An independent chunked objective computation and exact integer
occupancy and migration checks validate every returned assignment.
The reported full-domain gap is distinct from the restricted graph gap.
A completed diagnostic run does not imply the requested gap was met.
The CPU fixtures use 32-dimensional embeddings at large scales to bound
runner cost. CUDA backends can be selected explicitly; their default
tile size in this benchmark is 4,194,304 pairs. Fixture construction
and independent validation are excluded from the timed solver call.


Graph expansion can optionally reuse a feasible incumbent and the
preceding multiplier via `warm_rounds=True` in `solve_vectors`.
The historical labels and original objective remain unchanged.
The sparse interface also accepts `initial_solution` and
`initial_multiplier` independently. The initial solution must be
feasible on the supplied graph; a multiplier hint is used only if
it lies inside the first search bracket.

```sh
python benchmarks/vector_reassignment.py --n 100000 --k 1024 --dim 32 \
    --search secant --warm-rounds --work-limit 3000000000
```


The optional `warm_duals=True` vector control carries destination dual
potentials to expanded candidate graphs and rescales them when the
integer-cost representation changes. Row potentials are reconstructed
from the current feasible assignment. The initial residual epsilon is
recomputed, so a warm start does not assume optimality of the previous
assignment on the expanded graph. The sparse interface exposes
`initial_potential` (original cost units) and `rescale_potentials`
separately. Numerical bounds continue to be evaluated on original costs.

```sh
python benchmarks/vector_reassignment.py --n 100000 --k 1024 --dim 32 \
    --search secant --warm-rounds --warm-duals --work-limit 3000000000
```


Staged graph expansion (`staged_rounds=True`) allocates a share of the
remaining native work to each nonfinal round and limits its bisection
iterations to two. The final round receives the remaining allowance.
If a short solve finds no new edges without reaching its restricted gap
target, the next round refines the existing graph using the remaining
work. The policy is heuristic; it does not guarantee improvement over
unrestricted per-round optimization. The result's `round_history`
records graph sizes, feasible objectives, restricted and full-domain
bounds, multipliers, work allowances, work, solve counts and status.
The benchmark includes these diagnostics in its JSON output.

```sh
python benchmarks/vector_reassignment.py --n 1000000 --k 4096 --dim 32 \
    --search secant --warm-rounds --warm-duals --staged-rounds --rounds 4 \
    --work-limit 12000000000
```


Staged vector optimization retains the latest completed feasible
epsilon-scaling phase if a subsequent phase exhausts the work allowance.
The sparse interface enables the same behavior with `save_phases=True`.
Recovered phase assignments are checked for capacity and migration
feasibility; their potentials are evaluated against the original costs.
This does not certify penalized integer optimality. The checkpoint edge
scan counts toward native work, while allocation and potential copying,
like other setup operations, are outside that work count. A retained
phase counts as one returned penalized assignment in `flow_solves`.


### Extended work allowance

The million-vector convergence experiment repeats the staged
32-dimensional synthetic fixture with a 36-billion-unit native work
allowance instead of 12 billion. All other solver controls and the seed
are unchanged. Run time includes the complete vector solver and is
subject to host variability. The staged policy allocates work
proportionally to the remaining allowance, so the two runs need not
follow identical optimization trajectories. The comparison measures
quality under the two allowances, not a continuation of the smaller run.

```sh
python benchmarks/vector_reassignment.py --n 1000000 --k 4096 --dim 32 \
    --workers 4 --search secant --warm-rounds --warm-duals --staged-rounds \
    --rounds 4 --work-limit 36000000000 --output vector-1m-extended.json
```

The extended run is diagnostic and independently verifies occupancy,
migration and objective invariants. A successful process exit does not
imply that the requested full-domain normalized gap was achieved.


Staged secant search additionally optimizes the Lagrangian multiplier
with destination potentials held fixed. Let the adjusted cost be
(d_{ij}-p_j). For each row with positive migration weight (a_i),
the transition to the historical edge occurs at the nonnegative
breakpoint given by the historical adjusted cost minus the minimum
adjusted cost, divided by (a_i). A weighted order statistic of these
breakpoints maximizes the row-relaxed dual in the multiplier direction;
zero-weight rows contribute a constant. The numerical witness is
recomputed on the original costs before adoption. This coordinate
update does not solve the coupled occupancy/multiplier problem, but can
improve its lower bound without another transportation solve.
The sparse interface exposes it as `refine_multiplier=True`.


### MovieLens 25M user-embedding reassignment

The [MovieLens 25M dataset](https://grouplens.org/datasets/movielens/25m/)
contains ratings from a real movie recommendation service. A seeded
sample of 100,000 users is split chronologically within each user:
the first 80% of ratings form the historical snapshot, and all ratings
form the updated snapshot. This is a per-user retrospective simulation,
not a globally chronological deployment or recommendation accuracy
evaluation. L2-normalized sparse rating rows are projected onto the
same 32-dimensional truncated-SVD item basis fitted on historical
ratings, then normalized. Historical MiniBatchKMeans assignments define
256 destination occupancies. Updated centers are the means of updated
embeddings in their historical groups. Unit weights count changed
user assignments. The benchmark compares migration budgets of 1%, 5%
and 20%, reporting exact occupancy preservation, objective reduction,
numerical lower bounds, work and runtime. A nearest-center reference
ignores both constraints and reports its occupancy deviation separately.

Download the original archive from GroupLens and verify its published
checksum. The source archive is not bundled or redistributed. Only
aggregate metrics and dataset provenance are included in CI artifacts.
Use is subject to the [dataset terms](https://files.grouplens.org/datasets/movielens/ml-25m-README.html),
including attribution and restrictions on commercial use.

```sh
python -m pip install scipy pandas scikit-learn
python benchmarks/vector_reassignment.py --dataset movielens --archive ml-25m.zip \
    --n 100000 --k 256 --dim 32 --budget 0.01 0.05 0.2 \
    --tolerance 0.0001 --search secant --warm-rounds --warm-duals \
    --staged-rounds --rounds 4 --work-limit 3000000000
```

Reference: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens
Datasets: History and Context. ACM Transactions on Interactive Intelligent
Systems 5(4), Article 19. https://doi.org/10.1145/2827872.


### CUDA release validation

On a CUDA 12-capable Linux host, run the complete regression suite,
a ten-million-vector reduced-cost scan and the million-vector
end-to-end assignment benchmark:

```sh
bash benchmarks/validate_release_cuda.sh
```

The large scan processes 10 million 128-dimensional vectors against
4,096 centers in independent batches of 250,000 rows. Nonzero migration
penalties and destination potentials exercise reduced-cost selection.
Every CSR index, cost and batch row-minimum sum is compared against
the FP64 reference. Both scans include model setup and CSR assembly,
excluding fixture generation, comparisons and initial warm-up.
This measures streamed processing of 40.96 billion pairs, not
simultaneously resident ten-million-row graph construction or
ten-million-object transportation optimization. The aggregate row-minimum
sum combines batch sums, so its rounding order may differ from a
single resident scan. Results record CuPy pool allocations after
each scan, not peak memory. JSON output is updated after every verified
batch. The runner also records the commit, software versions and GPU
configuration and checks that every CUDA test runs without skips and
the million-vector full-domain gap target is achieved.
