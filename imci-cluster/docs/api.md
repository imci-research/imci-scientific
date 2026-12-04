# API reference

The public namespace is `imci.cluster`. See [usage examples](../README.md#usage),
[CUDA fitting](../README.md#cuda-fitting), [bandwidth analysis](../README.md#bandwidth-analysis)
and [numerical methods](methods.md).

| Public symbol | Purpose |
| --- | --- |
| `QuantumClustering` | Fit Gaussian quantum clusters and predict assignments |
| `QuantumPotential` | Evaluate potential values and gradients |
| `ClusteringResult` | Clustering outcomes and numerical diagnostics |
| `scan_bandwidths` | Fit independently across supplied bandwidths |
| `analyze_bandwidths` | Analyze already computed bandwidth partitions |
| `BandwidthAnalysis` | Partition analysis and sampled stability intervals |
| `BandwidthPartition` | Results for one bandwidth |
| `BandwidthTransition` | Adjacent partition comparison |
| `MembershipLink` | Membership relationship across partitions |
| `StableInterval` | Sampled interval of partition agreement |

Construct `QuantumClustering(sigma=0.5)`, then call `fit_predict(X)`
or predict new observations in the fitted potential. The cluster
representatives are available in `cluster_centers_`. Prediction
supports `return_diagnostics=True`; unresolved observations receive
label -1. Bandwidth is in input coordinate units. The model does not
standardize input automatically.

For CUDA fitting select `device="cuda"` and `backend="fused"`,
`"matrix"` or `"auto"`. The default CPU path requires no CUDA.
Potential evaluation and prediction use the CPU implementation.
Run calibration explicitly when using measured backend selection.
`backend_`, `device_` and `batch_size_` record actual fit settings.

Use `QuantumPotential(X, sigma=0.5).evaluate(X[:10])` for direct
potential and gradient evaluation. For bandwidth analysis,
`scan_bandwidths(X, [0.25, 0.5, 1.0], device="cpu")` returns sampled
partitions and stability diagnostics. Stability is not a bandwidth
recommendation or guarantee about unsampled values.

See public function and class docstrings for complete signatures.
