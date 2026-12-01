# Numerical validation

The results below are measured on specific synthetic problems, not general
performance or error bounds. Raw JSON files are retained in
[`benchmarks/results`](../benchmarks/results/). The Linux experiments used
1.0.0rc1; the macOS experiment used 1.0.0. The numerical source and test
assertions were unchanged between these versions.

## Quartic landscapes

Linux: Intel Core Ultra 9 285K, x86-64. macOS: Apple M5 Max, ARM64.
Both runs reported Python 3.13.11, NumPy 2.5.5, SciPy 1.18.1 and Numba
0.68.1. Timings are medians of five trials after warm-up, in milliseconds.
For each parallel implementation the table selects the fastest tested worker
configuration; SciPy is serial. The Linux worker settings were 1, 4, 16,
24 and automatic; on macOS they were 1, 4, 8, 16 and automatic. Numba used
only positive worker settings. CPU execution only.

| Landscape | Starts | Linux SciPy | Linux Numba | Linux IMCI | macOS SciPy | macOS Numba | macOS IMCI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Separable 2D | 1,000 | 56.807 | 0.348 | 0.270 | 43.909 | 0.408 | 0.578 |
| Separable 2D | 10,000 | 568.660 | 2.394 | 3.017 | 455.570 | 2.267 | 2.357 |
| Rotated 2D | 3,000 | 174.933 | 0.769 | 1.199 | 136.670 | 0.718 | 0.963 |
| Rotated 3D | 3,000 | 181.187 | 1.648 | 1.518 | 144.974 | 1.402 | 1.437 |
| Anisotropic 3D | 3,000 | 183.449 | 1.651 | 1.335 | 145.110 | 1.398 | 1.448 |
| Rotated 4D | 3,000 | 199.295 | 3.922 | 2.417 | 157.127 | 3.134 | 2.637 |

Every configuration recovered all known roots, with no unmatched or
misclassified representatives. On each platform, IMCI converged on all
23,000 starts per worker configuration; SciPy accepted 22,990 and Numba
21,736. These counts do not multiply by worker configurations or repeats.
Maximum IMCI representative distances to known roots were 2.64e-15 on
Linux and 3.51e-15 on macOS. These are representative audits, not independent
error measurements of every local solve.

The SciPy and Numba baselines exploit known separable structure. IMCI uses
the expanded sparse polynomial. SciPy uses a different local algorithm and
function-evaluation budget. Numba JIT compilation is excluded. Numba is
faster than IMCI in all serial comparisons and in two of six best-parallel
comparisons on Linux and five of six on macOS. The 4D polynomial generated
44 nonzero terms on macOS and 45 on Linux; cross-platform timings are not
strictly matched for that case. These comparisons are specific to the tested workloads and implementations.

Reproduce the comparison using `benchmarks/rotated_quartics.py` with
`--starts 1000 10000 --stress-starts 3000 --repeats 5` and the appropriate
worker list. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`.

## Aggregation

On Linux, automatic worker selection gave the following full-batch runtimes.
Both paths use the same local solver; the Python path materializes per-start
outcomes and clusters them in Python, whereas native aggregation returns
only the aggregated results.

| Starts | Python path (ms) | Native path (ms) | Ratio |
|---|---:|---:|---:|
| 1,000 | 7.380 | 0.354 | 20.87 |
| 10,000 | 75.498 | 3.443 | 21.93 |
| 100,000 | 872.425 | 26.586 | 32.82 |

All 15 configurations had exact result parity. Reproduce with
`benchmarks/aggregation.py --starts 1000 10000 100000 --workers 1 4 16 24 0 --repeats 5`.

## Gaussian quantum potentials

In the Linux RC1 benchmark, 41,945 of 42,000 specialized-evaluator starts
converged. All returned representatives passed the reported residual and
classification checks. Two of three 4D product runs missed one of 81 roots;
the asymmetric cloud agreed with an independent SciPy search on 11
candidates per seed, without establishing completeness.

For three matched problems (2,000 starts, three seeds), specialized
quantum evaluation gave median batch times of 0.509, 0.613 and 0.708 ms,
versus 4.714, 4.948 and 11.255 ms for general expressions. The specialized
model remained finite on all probes; the expression model failed nine
far-field evaluations. These are measured results for those cases only.

The 80-digit Decimal reference audit included 54 finite probes. The
maximum componentwise scaled errors for value, gradient and Hessian were
2.47e-16, 1.33e-15 and 8.88e-16. Scaling divides absolute error by the
maximum of one and the magnitude of the reference component. The earlier
double-precision quotient reference exhibits larger far-field discrepancies;
these are not equivalent to the high-precision reference errors.

## Discovery coverage

Twenty seeds per strategy and budget on a known 81-root 4D quantum
landscape, Linux RC1:

| Starts | Uniform complete runs | Adaptive complete runs | Uniform median ms | Adaptive median ms |
|---|---:|---:|---:|---:|
| 512 | 0/20 | 0/20 | 0.351 | 6.822 |
| 2,000 | 13/20 | 9/20 | 1.060 | 11.179 |
| 8,000 | 20/20 | 20/20 | 4.199 | 22.410 |

All 420,480 starts converged. The adaptive heuristic did not improve
coverage on this landscape and increased runtime. Use uniform starts as
a general-purpose baseline. Neither strategy certifies completeness.

Reproduce with `benchmarks/quantum.py` and `benchmarks/release_audit.py`
using their default settings. See [benchmark commands](../benchmarks/README.md)
and [methods](methods.md) for additional experiments and limitations.
