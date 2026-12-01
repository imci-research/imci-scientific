# Benchmarks

Build the release extension before running native benchmarks. The reference comparisons require SciPy; the rotated-quartic comparison also supports Numba if installed.

```sh
python benchmarks/multistart.py --starts 100 1000 10000 --workers 1 4 0 --repeats 5
python benchmarks/aggregation.py --repeats 5
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/rotated_quartics.py --repeats 5
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/scaling.py --starts 2000 --repeats 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/convergence.py --starts 2000 --repeats 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/globalization.py --starts 2000 --repeats 3
```

The aggregation benchmark compares two aggregation paths using the same native solver. The SciPy and Numba comparisons use different algorithms or polynomial representations; their timings are workload-specific. Numba compilation is excluded from timed trials. The scaling and convergence experiments audit individual outcomes separately from retained representatives. Targeted starts use known root neighborhoods and must not be interpreted as blind discovery.

Record the commit, package and dependency versions, CPU, thread settings, and raw JSON results for each experiment. Preserve historical results with the source version that produced them.

The globalization benchmark uses the same normalized model, starts, iteration budgets and correction tolerance for all three native methods. Newton line searches may evaluate multiple trial gradients per iteration; trust-region rejections count toward the budget. Compare elapsed time as well as iteration counts.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/discovery.py --budgets 32 128 512 2000 --repeats 3
```

The discovery comparison uses the same solve budget and solver settings
for uniform, Latin hypercube and adaptive starts. Known roots are used
only for auditing retained representatives. Hit-weighted diagnostics
describe clusters, not independent per-start errors.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/expressions.py --starts 2000 --repeats 3
```

The expression benchmark checks derivatives against closed-form expressions
and independently audits retained stationary points. The quartic also compares
the specialized polynomial evaluator with the expression evaluator using the
same solver and absolute tolerances.

Gaussian quantum potentials: `python benchmarks/quantum.py --output quantum_results.json`.
Analytic product cases have known roots; the asymmetric cloud uses an independent SciPy search, not a completeness oracle.

`python benchmarks/release_audit.py` compares quantum derivatives with an
80-digit Decimal quotient reference and compares uniform and adaptive
coverage on a four-dimensional product. Scaled errors are componentwise
absolute errors divided by the greater of one and the reference magnitude.

## Interpretation

Report timings alongside root coverage and convergence rates. The rotated-quartic
comparison uses absolute tolerances and does not enable the optional Newton-correction
criterion. It excludes Numba compilation and compares serial SciPy with both serial
and parallel IMCI. The Numba and SciPy baselines exploit known separable structure;
these are comparisons of specific implementations, not of programming languages.
The aggregation benchmark includes the local solver and Python result conversion,
not just the clustering loop.

The high-precision audit reports sampled errors, not a certified error bound.
The coverage benchmark uses an analytic 81-root landscape; it does not establish
completeness for arbitrary potentials.
