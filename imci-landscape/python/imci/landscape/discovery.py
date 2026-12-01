"""Budgeted multistart search over a box of initial coordinates."""

from collections import Counter
from dataclasses import replace

import numpy as np

from .api import Polynomial, SearchResult, critical_points
from .expression import Expression
from .quantum import QuantumPotential


def _proposals(points, lower, span, count, rng):
    if count == 0:
        return np.empty((0, len(lower)))
    z = np.asarray([p.x for p in points], dtype=float).reshape(-1, len(lower))
    with np.errstate(over="ignore", invalid="ignore"):
        z = (z - lower) / span
    z = z[np.all((z >= 0) & (z <= 1), axis=1)]
    if not len(z):
        return rng.random((count, len(lower)))
    if len(z) > 64:
        z = z[np.sort(rng.choice(len(z), 64, replace=False))]
    distances = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=2)
    pairs = set()
    for i, row in enumerate(distances):
        for j in np.argsort(row, kind="stable"):
            if i != j and row[j] > 0:
                pairs.add(tuple(sorted((i, int(j)))))
                break
    pairs = sorted(pairs, key=lambda ij: (distances[ij], ij))
    candidates = []
    seen = set(map(tuple, z))

    def append(candidate):
        if np.all((candidate >= 0) & (candidate <= 1)):
            key = tuple(candidate)
            if key not in seen:
                seen.add(key)
                candidates.append(candidate)

    # Nearest-neighbor interpolation probes the region between known roots.
    for fraction in (0.5, 0.25, 0.75):
        for i, j in pairs:
            append((1 - fraction) * z[i] + fraction * z[j])
            if len(candidates) == count:
                return np.asarray(candidates)
    # Explore a range of local scales without assuming a root separation.
    for _ in range(8 * count):
        i = rng.integers(len(z))
        direction = rng.normal(size=len(lower))
        norm = np.linalg.norm(direction)
        if norm == 0:
            continue
        radius = 10.0 ** rng.uniform(-5.0, -0.3)
        append(z[i] + radius * direction / norm)
        if len(candidates) == count:
            return np.asarray(candidates)
    candidates.extend(rng.random((count - len(candidates), len(lower))))
    return np.asarray(candidates).reshape(count, len(lower))


def _merge(results, dedup_tol):
    statuses = Counter()
    candidates = []
    for result in results:
        statuses.update(result.statuses)
        candidates.extend(result.points)
    candidates.sort(key=lambda p: (p.residual, p.x))
    points = []
    for p in candidates:
        for i, q in enumerate(points):
            if np.linalg.norm(np.subtract(p.x, q.x)) <= dedup_tol:
                points[i] = replace(q, hits=q.hits + p.hits)
                break
        else:
            points.append(p)
    return SearchResult(
        tuple(sorted(points, key=lambda p: p.x)),
        dict(statuses),
        sum(r.starts for r in results),
        dedup_tol,
        results[0].backend,
    )


def discover_critical_points(
    model: Polynomial | Expression | QuantumPotential,
    bounds,
    *,
    budget=1000,
    seed=42,
    dedup_tol=1e-5,
    **solver_options,
):
    """Search using uniform starts followed by root-informed starts.

    Bounds have shape (dimension, 2) and restrict starting points only.
    Budget is the total number of local solves, including failed searches.
    At most one quarter of starts are allocated to adaptive proposals.
    Other keyword arguments are passed to critical_points. Results from
    the two batches are merged by representative distance; this need not
    reproduce one-shot greedy clustering for nontransitive neighborhoods.
    Discovery is heuristic and does not establish completeness.
    """
    if not isinstance(model, (Polynomial, Expression, QuantumPotential)):
        raise TypeError("model must be a Polynomial, Expression or QuantumPotential")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError("budget must be a positive integer")
    b = np.asarray(bounds, dtype=float)
    if b.shape != (model.dimension, 2) or not np.isfinite(b).all():
        raise ValueError("bounds must be finite with shape (dimension, 2)")
    lower = b[:, 0]
    with np.errstate(over="ignore"):
        span = b[:, 1] - lower
    if not np.all(np.isfinite(span) & (span > 0)):
        raise ValueError("bounds must have positive finite widths")
    rng = np.random.default_rng(seed)
    n_adaptive = budget // 4
    uniform = rng.uniform(lower, b[:, 1], size=(budget - n_adaptive, model.dimension))
    options = dict(dedup_tol=dedup_tol, **solver_options)
    if not n_adaptive:
        return critical_points(model, uniform, **options)
    n_pilot = (budget + 1) // 2
    pilot = critical_points(model, uniform[:n_pilot], **options)
    proposals = _proposals(pilot.points, lower, span, n_adaptive, rng)
    starts = np.concatenate((uniform[n_pilot:], lower + span * proposals))
    # Bound arithmetic can round a proposal just outside the original box.
    starts = np.clip(starts, lower, b[:, 1])
    second = critical_points(model, starts, **options)
    return _merge((pilot, second), dedup_tol)
