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
