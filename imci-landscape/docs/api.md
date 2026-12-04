# API reference

The public namespace is `imci.landscape`. See [usage examples](../README.md#usage)
and [numerical methods](methods.md) for model semantics, tolerances and
limitations.

| Public symbol | Purpose |
| --- | --- |
| `Polynomial` | Sparse real polynomial model; construct with `from_terms` |
| `Expression` | Scalar expression model with automatic derivatives |
| `QuantumPotential` | Equal-bandwidth Gaussian quantum potential |
| `critical_points` | Search from explicitly supplied starts |
| `discover_critical_points` | Search from a bounded distribution of starts with adaptive allocation |
| `CriticalPoint` | Retained point, classification and diagnostics |
| `SearchResult` | Retained points and search outcomes |

Use `critical_points(f, starts, x_tol=1e-8)` for a multistart search.
The default method is Newton; `method="dogleg"` and
`method="regularized"` select trust-region alternatives. The optional
coordinate tolerance is a local Newton-correction test rather than
a certified bound. The result exposes `points` and `statuses`;
each retained point exposes coordinates (`x`), kind, residual and hits.
For bounded starting distributions use
`discover_critical_points(f, bounds, budget=1000, seed=42)`.
Bounds constrain starts, not returned roots.

See the public function and class docstrings for complete signatures;
the [README](../README.md) describes supported models and input limits.
