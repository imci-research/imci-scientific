# IMCI Assign

Development candidate for sparse assignment with exact occupancies and one
weighted historical reassignment budget. Not released.

```python
from imci.assign import solve_sparse

r = solve_sparse(
    [0, 2, 4], [0, 1, 0, 1], [4., 0., 0., 4.],
    [0, 1], [1, 1], [1, 1], 2,
)
print(r.labels, r.objective, r.lower_bound, r.migration)
```

CSR destinations must be sorted and unique within rows. An initially feasible
assignment is mandatory. The budget counts integer costs of changed rows.
The solver returns a feasible incumbent and a numerical lower bound over
the supplied graph. It does not claim exact budget-constrained optimality.
Negative finite assignment costs are permitted. Native penalized costs are
rounded; bounds are recomputed from original floating-point costs. Bounds
are not interval certificates. The work limit counts native optimization
operations, not seconds; interrupted native optimization work is included.
Graph construction and cost updates are not counted.

The native solver uses epsilon-scaling push-relabel on a bipartite residual
network. There are no replicated capacity slots. Current Python-to-Rust
transfer uses vectors; graph topology and the last feasible flow persist
across multiplier solves. Price warm starts are optional (warm_prices=False
resets prices). Interrupted solves restore the last feasible flow. Vector
pricing, variable occupancy bounds and CUDA are not implemented.

Development: CPython 3.10–3.13, Rust, NumPy, maturin and pytest.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
```

License: But Not Amazon License 1.0. See LICENSE. Release dependency locking
and third-party notices must be completed before distribution.

Run the synthetic scaling benchmark with `python benchmarks/scale.py`.

The native optimizer uses periodic global price updates based on reverse
shortest paths to residual deficit nodes. The development scaling gate
requires a completed solve and a normalized bound gap of at most 1% on
its synthetic fixtures. `benchmarks/compare_transport.py` compares the
unconstrained integer transportation subproblem against OR-Tools (an
optional benchmark dependency, not a runtime dependency).
