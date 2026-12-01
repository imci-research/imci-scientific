"""Polynomial test cases with analytic stationary points and derivatives."""

import itertools
from collections import Counter

import numpy as np

EIG_ATOL, EIG_RTOL = 1e-7, 1e-10
MATCH = 1e-5  # spatial accuracy criterion, independent of deduplication


def coupled(c):
    # f = x^4 + y^4 - 2(x^2+y^2) + c*x^2*y^2
    # For c>0, c != 2, the gradient equations give exactly these 9 roots.
    a = np.sqrt(2 / (2 + c))
    exact = np.array(
        [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        + list(itertools.product([-a, a], repeat=2)),
        dtype=float,
    )
    terms = {(4, 0): 1.0, (0, 4): 1.0, (2, 0): -2.0, (0, 2): -2.0, (2, 2): c}

    def gh(x):
        u, v = x
        return np.array(
            [
                4 * u * (u * u - 1) + 2 * c * u * v * v,
                4 * v * (v * v - 1) + 2 * c * v * u * u,
            ]
        ), np.array(
            [
                [12 * u * u - 4 + 2 * c * v * v, 4 * c * u * v],
                [4 * c * u * v, 12 * v * v - 4 + 2 * c * u * u],
            ]
        )

    return dict(name=f"coupled_c{c:g}", terms=terms, exact=exact, gh=gh, box=2.0)


def shear(a):
    # f = x^4 - 2x^2 + (y-a*x^2)^2. Invertible nonlinear shear;
    # gy=0 forces y=a*x^2, then gx=4x(x^2-1).
    terms = {(4, 0): 1 + a * a, (2, 0): -2.0, (0, 2): 1.0, (2, 1): -2 * a}
    exact = np.array([[-1, a], [0, 0], [1, a]], dtype=float)

    def gh(x):
        u, v = x
        z = v - a * u * u
        return np.array([4 * u * (u * u - 1) - 4 * a * u * z, 2 * z]), np.array(
            [
                [12 * u * u - 4 - 4 * a * z + 8 * a * a * u * u, -4 * a * u],
                [-4 * a * u, 2.0],
            ]
        )

    return dict(
        name=f"nonlinear_shear_a{a:g}", terms=terms, exact=exact, gh=gh, box=2.0
    )


def close_roots(a, scale=1.0):
    # f = scale*(x^4 - 2a^2*x^2 + y^2); exactly 3 stationary points.
    terms = {(4, 0): scale, (2, 0): -2 * a * a * scale, (0, 2): scale}
    exact = np.array([[-a, 0], [0, 0], [a, 0]], dtype=float)

    def gh(x):
        u, v = x
        return scale * np.array([4 * u * (u * u - a * a), 2 * v]), scale * np.array(
            [[12 * u * u - 4 * a * a, 0.0], [0.0, 2.0]]
        )

    return dict(
        name=f"close_a{a:g}_scale{scale:g}", terms=terms, exact=exact, gh=gh, box=2.0
    )


def classify(h):
    e = np.linalg.eigvalsh(h)
    t = EIG_ATOL + EIG_RTOL * np.max(np.abs(e))
    return (
        "degenerate"
        if np.any(np.abs(e) <= t)
        else "minimum"
        if np.all(e > t)
        else "maximum"
        if np.all(e < -t)
        else "saddle"
    )


def expected(c):
    return [classify(c["gh"](x)[1]) for x in c["exact"]]


def diagnostics(c, points, grad_tol):
    # points: (coordinate, classification, hit count). Raw outcomes have hits=1.
    kinds = expected(c)
    found = set()
    counts = Counter()
    matched_hits = 0
    wrong_hits = 0
    max_dist = 0.0
    max_res = 0.0
    min_dist_by_root = [None] * len(kinds)
    for x, k, hits in points:
        x = np.asarray(x)
        ds = np.linalg.norm(c["exact"] - x, axis=1)
        i = int(np.argmin(ds))
        dist = float(ds[i])
        res = float(np.linalg.norm(c["gh"](x)[0]))
        hits = int(hits)
        max_dist = max(max_dist, dist)
        max_res = max(max_res, res)
        if not np.isfinite(dist) or not np.isfinite(res):
            counts["nonfinite_hits"] += hits
            continue
        if res > grad_tol:
            counts["independent_residual_fail_hits"] += hits
        if dist > MATCH:
            counts["spatially_inaccurate_hits"] += hits
            continue
        found.add(i)
        matched_hits += hits
        counts["matched_representatives"] += 1
        if k != kinds[i]:
            wrong_hits += hits
            counts["wrong_classification_representatives"] += 1
        old = min_dist_by_root[i]
        min_dist_by_root[i] = dist if old is None else min(dist, old)
    return dict(
        expected_roots=len(kinds),
        found_roots=len(found),
        missing_root_indices=sorted(set(range(len(kinds))) - found),
        reported_points=len(points),
        matched_hits=matched_hits,
        wrong_classification_hits=wrong_hits,
        duplicate_root_representatives=counts["matched_representatives"] - len(found),
        spatially_inaccurate_hits=counts["spatially_inaccurate_hits"],
        independent_residual_fail_hits=counts["independent_residual_fail_hits"],
        nonfinite_hits=counts["nonfinite_hits"],
        max_distance=max_dist if np.isfinite(max_dist) else None,
        max_gradient_residual=max_res if np.isfinite(max_res) else None,
        min_distance_by_root=min_dist_by_root,
    )


def make_starts(c, n, seed, mode):
    rng = np.random.default_rng(seed)
    if mode == "uniform":
        return rng.uniform(-c["box"], c["box"], (n, 2))
    # Targeted starts sample the central root neighborhood; analyze separately.
    a = abs(c["exact"][0, 0])
    return rng.uniform(-1.0, 1.0, (n, 2)) * np.array([a * 0.25, a * 0.25])
