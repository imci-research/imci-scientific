# Validation

The computational validation source is commit
[`57adefb6c4e7555d3e2371d3c8411e434bd9f81f`](https://github.com/imci-research/imci-scientific/commit/57adefb6c4e7555d3e2371d3c8411e434bd9f81f).
CPU workflow [49](https://github.com/imci-research/imci-scientific/actions/runs/47418838529)
passed 419 tests and skipped 84 CUDA cases. Installed development wheels
passed on all 12 Linux/macOS/Windows and CPython 3.10–3.13 configurations
([workflow](https://github.com/imci-research/imci-scientific/actions/runs/47418838647)).
The RTX 5090 validation archive recorded 503 tests, zero failures, zero
errors and zero skips. The latter is a local hardware run, not CI.

## Million-vector synthetic assignment

Seed 42, 4,096 centers, dimension 32, candidate width 8, weighted
migration budget 599,714. The staged secant solver with warm rounds,
warm duals and tolerance 0.05 returned a feasible assignment after
three rounds and six penalized assignments. Objective 88,226,789.367;
numerical full-domain lower bound 88,195,319.369; historical objective
104,050,582.684; normalized gap 0.198483%; migration 598,214;
20,652,310 retained edges and nine billion counted work units.
The CI CPU run took 300.920 s; the local GPU-assisted run took
163.879 s. The machines differ, so this is not an isolated GPU speedup.

## Streamed CUDA reduced-cost scans

RTX 5090, compute capability 12.0, driver API 13.0, runtime 12.9,
CuPy 14.2.0, NumPy 2.5.5, CPython 3.12.3. Ten million 128-dimensional
vectors, 4,096 centers, width 8, 40 batches of 250,000 rows, 4,194,304
pairs per tile. The GEMM and FP64 scans agreed exactly on every CSR
array and each batch row-minimum sum, as reported by the validation runner.

| Metric | FP64 | GEMM |
| --- | ---: | ---: |
| Total setup and scan (s) | 62.8001 | 9.8167 |
| Scan only (s) | 61.6201 | 6.8724 |
| Retained edges | 89,973,324 | 89,973,324 |
| Pairs/s including setup | 652,228,128 | 4,172,488,800 |
| Maximum retained pool bytes | 537,006,080 | 906,292,224 |

9,800 GEMM tiles, zero fused-fallback tiles. Timings exclude fixture
generation, validation comparisons and warm-up. Retained pool bytes
are not peak GPU memory. The test scans 40.96 billion pairs in batches;
it does not optimize a ten-million-object assignment.

## Public recommendation data

[MovieLens workflow](https://github.com/imci-research/imci-scientific/actions/runs/47418838789):
100,000 users, 256 groups, 32-dimensional embeddings. Historical
objective 27,579.5084. A per-user chronological split and a fixed
historical SVD basis simulate updated user embeddings. All occupancies
and migration budgets were satisfied.

| Migration budget | Changed users | Objective | Normalized gap | Solver s |
| --- | ---: | ---: | ---: | ---: |
| 1% | 999 | 27,170.5207 | 0.083293% | 27.711 |
| 5% | 4,962 | 26,369.9158 | 0.428255% | 17.298 |
| 20% | 20,000 | 25,417.1996 | 0.280689% | 5.566 |

The unconstrained nearest-center reference objective was 25,149.0654
with 30,498 changed users and occupancy L1 deviation 7,100.
This is a retrospective assignment-quality experiment, not a measure
of recommendation accuracy. See the [benchmark methods](../benchmarks/README.md)
for dataset attribution and experimental controls.

Results characterize the tested fixtures and hardware, not arbitrary
graphs, data distributions or GPU architectures.
