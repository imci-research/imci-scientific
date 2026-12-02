# Numerical validation

The recorded benchmarks use an Intel Core Ultra 9 285K (24 CPU workers), an
NVIDIA RTX 5090, Linux x86-64, CPython 3.13.11, NumPy 2.5.5 and CuPy 14.2.0.
They describe the development experiments preceding Cluster 1.0.0; they do not
establish performance or GPU compatibility on other machines.

## Classical quantum clustering

The comparison with Falcondale 0.4.1 uses its fixed-bandwidth
`SchrodingerClustering._fit_sigma` method, rather than its bandwidth grid
search. Both methods use the Horn–Gottlieb Gaussian potential, with different
descent and stopping rules. IMCI also checks representative curvature.
The median of three measured fits is recorded after warm-up.

For eight datasets (150–2048 observations), allowing 24 CPU workers, the
ratio of Falcondale's default-tolerance runtime to IMCI's Rust runtime was
93.3–256.0, with a median of 110.7. Five datasets gave identical partitions.
Differences in the other three cannot be interpreted as a pure language or
kernel speed comparison. Falcondale reached its iteration cap in several
cases. The tighter-tolerance experiments are recorded separately.

## CPU and CUDA fitting

Selected timings from the integrated backend experiment, in seconds:

| Observations | Dimensions | Rust | Fused CUDA | CUDA matrix |
| ---: | ---: | ---: | ---: | ---: |
| 2048 | 2 | 0.04860 | 0.01362 | 0.04955 |
| 20000 | 2 | 4.10758 | 0.98631 | 2.25248 |
| 20000 | 16 | 10.75548 | 4.69321 | 2.45513 |
| 20000 | 64 | 36.10062 | 16.82620 | 3.65220 |

All 134 configurations completed. The 96 backend comparisons against Rust
had adjusted Rand index 1 and complete assignment agreement. The maximum
observed CUDA speedup over 24-worker Rust was 9.88. These timings include
construction, descent, grouping and representative verification but exclude
cold-start CUDA compilation from the median. Cold-start timings are recorded
separately. Larger workloads are well-separated synthetic Gaussian blobs;
quadratic computational scaling remains. Automatic backend selection in 1.0.0 uses an explicitly generated local
calibration profile; the earlier fixed dispatch thresholds are not used.

The 80-digit arithmetic audit contains 108 probes per backend. Maximum
componentwise scaled error was 2.73e-16 for Rust, 2.22e-16 for fused CUDA and
5.55e-16 for the CUDA matrix implementation. The stress cases include far-field,
rotated and translated coordinates. Scaled error does not imply small absolute
error in every tangent direction, particularly far from the data.

## Limits

Classical QC can produce poor partitions on nonconvex data. The choice of
bandwidth and endpoint grouping tolerance affects the result; agreement of
partitions does not certify their scientific interpretation. The sampled
bandwidth analysis exposes partition changes but does not choose an optimum.
Neither the solver nor its curvature test certifies complete discovery of all
potential minima. Predictions can differ from training labels because training
uses transitive grouping while prediction matches individual representatives.

The complete recorded benchmark outputs are in
[`benchmarks/results`](../benchmarks/results/). See
[benchmark instructions](../benchmarks/README.md) for reproduction commands.
