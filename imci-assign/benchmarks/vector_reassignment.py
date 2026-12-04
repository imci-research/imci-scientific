"""End-to-end fixed-occupancy reassignment after centroid updates."""

import argparse
from dataclasses import asdict
import json
import math
import platform
from time import perf_counter

import numpy as np

from imci.assign import solve_vectors


def synthetic(n, k, dim, seed):
    rng = np.random.default_rng(seed)
    deployed = rng.normal(size=(k, dim))
    historical = np.arange(n, dtype=np.int64) % k
    vectors = rng.standard_normal((n, dim), dtype=np.float64)
    for start in range(0, n, 65536):
        stop = min(start+65536, n)
        vectors[start:stop] += deployed[historical[start:stop]]
    centers = deployed + 1.5*rng.normal(size=deployed.shape)
    weights = rng.integers(1, 6, n, dtype=np.int64)
    return vectors, centers, historical, weights


def digits(seed):
    from sklearn.cluster import KMeans
    from sklearn.datasets import load_digits

    x = load_digits().data.astype(np.float64)/16.0
    rng = np.random.default_rng(seed)
    train = rng.permutation(len(x))[:len(x)//4]
    model = KMeans(n_clusters=32, n_init=10, random_state=seed)
    model.fit(x[train])
    old = model.predict(x).astype(np.int64)
    # Update the deployed centers from all observations, retaining their IDs.
    centers = model.cluster_centers_.copy()
    for j in range(len(centers)):
        if np.any(old == j):
            centers[j] = x[old == j].mean(axis=0)
    # Unit migration weights model the number of records reassigned.
    return x, centers, old, np.ones(len(x), dtype=np.int64)


def objective(x, c, labels):
    parts = []
    for first in range(0, len(x), 65536):
        last = min(len(x), first+65536)
        delta = x[first:last]-c[labels[first:last]]
        parts.append(float(np.sum(delta*delta, dtype=np.float64)))
    return math.fsum(parts)


def evaluate(x, c, old, weights, args, fraction):
    n, dim = x.shape
    k = len(c)
    capacity = np.bincount(old, minlength=k)
    budget = int(weights.sum()*fraction)
    historical_cost = objective(x, c, old)
    start = perf_counter()
    result = solve_vectors(
        x, c, old, weights, capacity, budget,
        candidate_count=min(args.width, k),
        max_rounds=args.rounds, gap_target=args.gap,
        bisections=16, work_limit=args.work_limit, workers=args.workers,
        backend=args.backend, device=args.device, tile_pairs=args.tile_pairs,
        recover_cycles=True, transport_tolerance=args.tolerance,
        multiplier_search=args.search, warm_rounds=args.warm_rounds,
        warm_duals=args.warm_duals, staged_rounds=args.staged_rounds,
    )
    elapsed = perf_counter()-start
    observed = objective(x, c, result.labels)
    migration = int(weights[result.labels != old].sum())
    assert np.array_equal(np.bincount(result.labels, minlength=k), capacity)
    assert migration == result.migration <= budget
    assert np.isclose(result.objective, observed, rtol=1e-12, atol=1e-10)
    assert np.isclose(result.initial_objective, historical_cost, rtol=1e-12, atol=1e-10)
    assert result.objective <= historical_cost+1e-9*max(1.0, historical_cost)
    assert result.lower_bound <= observed+1e-9*max(1.0, observed)
    if result.status == "gap_target":
        assert result.normalized_gap <= args.gap
    row = dict(
        n=n, k=k, dim=dim, budget_fraction=fraction, budget=budget,
        migration=migration, changed_rows=int(np.count_nonzero(result.labels != old)),
        historical_objective=historical_cost, objective=result.objective,
        lower_bound=result.lower_bound,
        restricted_lower_bound=result.restricted_lower_bound,
        normalized_gap=result.normalized_gap if math.isfinite(result.normalized_gap) else None,
        status=result.status, rounds=result.rounds, work=result.work,
        flow_solves=result.flow_solves, edges=result.graph.edges,
        seconds=elapsed, round_history=[asdict(item) for item in result.round_history],
    )
    if args.dataset == "digits":
        # Independent unconstrained reference: no occupancies or migration limit.
        distance = ((x[:, None, :]-c[None, :, :])**2).sum(axis=2)
        nearest = np.argmin(distance, axis=1)
        row["unconstrained_objective"] = float(distance[np.arange(n), nearest].sum())
        row["unconstrained_migration"] = int(weights[nearest != old].sum())
        row["unconstrained_occupancy_l1"] = int(np.abs(
            np.bincount(nearest, minlength=k)-capacity
        ).sum())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "digits", "movielens"], default="synthetic")
    parser.add_argument("--archive", help="Path to the original MovieLens 25M ZIP")
    parser.add_argument("--n", type=int, default=100000)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--gap", type=float, default=0.005)
    parser.add_argument("--budget", type=float, nargs="+", default=[0.2])
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--search", choices=["bisection", "secant"], default="bisection")
    parser.add_argument("--warm-rounds", action="store_true")
    parser.add_argument("--warm-duals", action="store_true")
    parser.add_argument("--staged-rounds", action="store_true")
    parser.add_argument("--work-limit", type=int, default=12000000000)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--backend", choices=["cpu", "cuda", "cuda_mixed", "cuda_fused", "cuda_gemm"],
                        default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tile-pairs", type=int, default=4194304)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="vector-reassignment.json")
    args = parser.parse_args()
    if not (args.n >= args.k > 0 and args.dim > 0
            and all(0 <= f <= 1 for f in args.budget)):
        parser.error("invalid dimensions or migration fraction")
    metadata = dict(vars(args), numpy=np.__version__, platform=platform.platform())
    if args.dataset == "movielens":
        if not args.archive:
            parser.error("--archive is required for MovieLens")
        from movielens import fixture as movielens_fixture, nearest_reference

        fixture, dataset_meta = movielens_fixture(
            args.archive, args.n, args.k, args.dim, args.seed,
        )
        metadata.update(dataset_meta)
        reference = nearest_reference(*fixture)
    else:
        fixture = digits(args.seed) if args.dataset == "digits" else synthetic(
            args.n, args.k, args.dim, args.seed,
        )
        reference = {}
    if args.dataset == "digits":
        import sklearn
        metadata["sklearn"] = sklearn.__version__
        metadata["source"] = "scikit-learn load_digits (UCI optical recognition of handwritten digits)"
    rows = []
    for fraction in args.budget:
        row = evaluate(*fixture, args, fraction)
        row.update(reference)
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        with open(args.output, "w") as f:
            json.dump(dict(metadata=metadata, results=rows), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
