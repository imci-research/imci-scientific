# Benchmarks

From the workspace root, with an active virtual environment:

```sh
python -m pip install -e './imci-cluster[dev,benchmark]'
python imci-cluster/benchmarks/native.py --workers 1 4 16 24 --repeats 3 --sizes 1000 2048 --output cluster-native-results.json
```

The kernel comparison uses the same four configurations as the earlier
kernel study. The fit comparison includes the original Iris, moons and
Gaussian blob examples and larger generated datasets. Kernel timings exclude
construction of the prepared native model; fit timings include construction,
descent, endpoint grouping and curvature classification. Numba compilation
is excluded, BLAS and Numba thread counts are set to the specified worker
count. NumPy and Numba baselines use batched descent in Python and SciPy's
radius graph; their postprocessing uses an independent curvature evaluation
using residuals from the descent. Floating-point reduction order, evaluation counts
and classification near tolerance boundaries can differ. Agreement metrics
and status counts are recorded with every runtime. Ground-truth synthetic
labels are not evidence of exhaustive stationary-point discovery.

The script saves results after each completed timing. Use `--sizes` and
`--dimensions` to adjust the workload; full exact QC can be expensive at
large N. Set `--skip-kernel` to restrict the experiment to fit comparisons.

## Fixed-bandwidth competitor and scaling comparisons

The following scripts use Linux or macOS process resource measurements.
Falcondale is a benchmark dependency only; it is not installed with Cluster.

```sh
python -m pip install 'falcondale==0.4.1'
python imci-cluster/benchmarks/compare.py --suite competitor --workers 1 24 --repeats 3 --output competitors.json
python imci-cluster/benchmarks/compare.py --suite scale --workers 24 --sizes 5000 10000 20000 --dimensions 2 16 64 --repeats 3 --output scaling.json
```

The fixed-bandwidth comparison excludes Falcondale's bandwidth search.
Its stopping criteria differ from Cluster's; speedups describe the complete
algorithms, not a controlled comparison of programming languages.

## Integrated CUDA backends

Install the optional CUDA extra and benchmark dependencies on a supported
machine with a compatible NVIDIA driver:

```sh
python -m pip install -e './imci-cluster[cuda12,benchmark]'
python imci-cluster/benchmarks/backend_audit.py --output backend-audit.json
python -m imci.cluster.calibrate --workers 24 --batch-size 4096
python imci-cluster/benchmarks/backends.py --workers 24 --batch 4096 --repeats 3 --output backends.json
```

The backend benchmark records first-fit time separately from the median
of subsequent fits, cluster agreement, independent CPU residual checks and
allocator statistics. The historical PyTorch measurements used for optional
comparisons are not a controlled comparison because verification changed
between versions. PyTorch is not required for reproduction of the current
backends. Recorded JSON files in `results/` retain the measured numerical
outputs; local absolute library paths in environment metadata were reduced to
library filenames. Large result records are maintained in the repository
rather than bundled in source distributions.

To assess the automatic selector on shapes not used by the default
calibration grid, run after calibration:

```sh
python imci-cluster/benchmarks/calibration_check.py --workers 24 --output calibration-check.json
```

The check compares warm complete fits using explicit and automatic backends
on a different seed and bandwidth. It reports the selected backend, fastest
measured backend, runtime ratio and partition agreement. Calibration is not
part of the measured fits.
