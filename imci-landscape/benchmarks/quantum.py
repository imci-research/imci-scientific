"""Gaussian quantum potentials: analytic roots and independent quotient derivatives."""

import argparse
import itertools
import json
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, root

from imci.landscape import Expression, QuantumPotential, critical_points
from cases import diagnostics, classify


def quotient_oracle(centers, sigma, x):
    """Differentiate numerator and denominator separately at a fixed shift."""
    t = (np.asarray(x) - centers) / sigma
    u = np.einsum("ij,ij->i", t, t) / 2
    w = np.exp(u.min() - u)
    g = t / sigma
    h = np.eye(t.shape[1]) / sigma**2
    gg = g[:, :, None] * g[:, None, :]
    dw = -w[:, None] * g
    ddw = w[:, None, None] * (gg - h)
    den = w.sum()
    dd = dw.sum(axis=0)
    ddd = ddw.sum(axis=0)
    f = np.dot(w, u) / den
    grad = ((u[:, None] * dw + w[:, None] * g).sum(axis=0) - f * dd) / den
    hess = (
        (
            u[:, None, None] * ddw
            + w[:, None, None] * h
            + dw[:, :, None] * g[:, None, :]
            + g[:, :, None] * dw[:, None, :]
        ).sum(axis=0)
        - f * ddd
        - np.outer(grad, dd)
        - np.outer(dd, grad)
    ) / den
    return f, grad, hess


def product_case(dim, active, a, sigma=1.0, rotate=False):
    centers = np.zeros((2**active, dim))
    centers[:, :active] = list(
        itertools.product([-a * sigma, a * sigma], repeat=active)
    )
    if a <= 1 / np.sqrt(2):
        roots = [0.0]
    else:

        def f(z):
            v = a * z
            return z - a * np.tanh(v) - a * a * z * (1 - np.tanh(v) ** 2)

        z = brentq(f, 1e-8, max(2 * a, 2.0), xtol=1e-14)
        roots = [-z * sigma, 0.0, z * sigma]
    exact = np.zeros((len(roots) ** active, dim))
    exact[:, :active] = list(itertools.product(roots, repeat=active))
    if rotate:
        q, _ = np.linalg.qr(np.random.default_rng(907 + dim).normal(size=(dim, dim)))
        centers, exact = centers @ q, exact @ q
    return centers, sigma, exact


def expression(centers, sigma):
    names = [f"x{i}" for i in range(centers.shape[1])]
    us = [
        "("
        + "+".join(f"({v}-({c:.17g}))**2" for v, c in zip(names, row))
        + f")/({2 * sigma * sigma:.17g})"
        for row in centers
    ]
    num = "+".join(f"({u})*exp(-({u}))" for u in us)
    den = "+".join(f"exp(-({u}))" for u in us)
    return Expression(f"({num})/({den})", names)


def independent_audit(result, oracle, exact=None):
    points = [(p.x, p.kind, p.hits) for p in result.points]
    if exact is not None:
        return diagnostics(
            dict(exact=exact, gh=lambda x: oracle(x)[1:]), points, 1.0001e-10
        )
    residuals = []
    wrong = 0
    for p in result.points:
        _, g, h = oracle(p.x)
        residuals.append(float(np.linalg.norm(g)))
        wrong += classify(h) != p.kind
    return dict(
        reported_points=len(points),
        max_gradient_residual=max(residuals, default=None),
        wrong_classification_representatives=wrong,
        independent_residual_fail_representatives=sum(
            v > 1.0001e-10 for v in residuals
        ),
    )


def scipy_candidates(oracle, starts):
    candidates = []
    for x in starts:
        sol = root(lambda z: oracle(z)[1], x, jac=lambda z: oracle(z)[2], method="hybr")
        if np.isfinite(sol.x).all() and np.linalg.norm(oracle(sol.x)[1]) <= 1e-10:
            if not any(np.linalg.norm(sol.x - q) <= 1e-5 for q in candidates):
                candidates.append(sol.x.copy())
    return np.asarray(candidates).reshape(-1, starts.shape[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="quantum_results.json")
    args = parser.parse_args()
    if min(args.starts, args.repeats) < 1:
        parser.error("starts and repeats must be positive")
    cases = [
        ("pair_subcritical", *product_case(2, 1, 0.5)),
        ("pair_supercritical", *product_case(2, 1, 1.0)),
        ("pair_rotated_8d", *product_case(8, 1, 1.0, rotate=True)),
        ("product_2d", *product_case(2, 2, 1.0)),
        ("product_rotated_3d", *product_case(3, 3, 1.0, rotate=True)),
        ("product_rotated_4d", *product_case(4, 4, 1.0, rotate=True)),
        (
            "asymmetric_cloud",
            np.array([[-1.2, -0.4], [0.7, -0.8], [0.3, 1.4], [1.5, 0.9], [-0.6, 0.7]]),
            0.6,
            None,
        ),
    ]
    data = dict(
        imci_version=version("imci-landscape"),
        platform=platform.platform(),
        numpy=np.__version__,
        python=platform.python_version(),
        starts=args.starts,
        seeds=args.seeds,
        workers=args.workers,
        repeats=args.repeats,
        rows=[],
    )
    for name, centers, sigma, exact in cases:
        dim = centers.shape[1]
        native = QuantumPotential(centers, sigma)
        oracle = lambda x: quotient_oracle(centers, sigma, x)
        models = [("quantum", native)]
        if name in ("pair_subcritical", "pair_supercritical", "product_2d"):
            models.append(("expression", expression(centers, sigma)))
        if exact is not None:
            assert max(np.linalg.norm(oracle(x)[1]) for x in exact) < 1e-10
        for seed in args.seeds:
            starts = np.random.default_rng(seed).uniform(
                -3 * sigma, 3 * sigma, (args.starts, dim)
            )
            # Direct exponential ratios may underflow at the far-field probe.
            probes = np.concatenate(
                (starts[: min(64, len(starts))], np.full((1, dim), 50 * sigma))
            )
            reference = scipy_candidates(oracle, starts) if exact is None else None
            for label, model in models:
                errors = []
                nonfinite_probes = 0
                for x in probes:
                    try:
                        got = model.evaluate(x)
                    except FloatingPointError:
                        nonfinite_probes += 1
                        continue
                    expected = oracle(x)
                    errors.append(
                        [
                            float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
                            for a, b in zip(got, expected)
                        ]
                    )
                opts = dict(grad_tol=1e-10, x_tol=1e-8, workers=args.workers)
                result = critical_points(model, starts, **opts)
                seconds = []
                for _ in range(args.repeats):
                    t = time.perf_counter()
                    other = critical_points(model, starts, **opts)
                    seconds.append(time.perf_counter() - t)
                    if other != result:
                        raise RuntimeError("non-deterministic result")
                diag = independent_audit(result, oracle, exact)
                comparisons = None
                if reference is not None:
                    native_points = np.asarray([p.x for p in result.points]).reshape(
                        -1, dim
                    )
                    comparisons = dict(
                        scipy_candidates=len(reference),
                        native_candidates=len(native_points),
                        scipy_only=sum(
                            not np.any(
                                np.linalg.norm(native_points - x, axis=1) <= 1e-5
                            )
                            for x in reference
                        ),
                        native_only=sum(
                            not np.any(np.linalg.norm(reference - x, axis=1) <= 1e-5)
                            for x in native_points
                        ),
                    )
                data["rows"].append(
                    dict(
                        case=name,
                        dimension=dim,
                        centers=len(centers),
                        sigma=sigma,
                        seed=seed,
                        representation=label,
                        seconds=seconds,
                        median_seconds=statistics.median(seconds),
                        statuses=result.statuses,
                        representatives=diag,
                        reference_comparison=comparisons,
                        derivative_max_abs_error=np.max(errors, axis=0).tolist()
                        if errors
                        else None,
                        nonfinite_probes=nonfinite_probes,
                        hit_accounting=sum(q.hits for q in result.points)
                        == result.statuses.get("converged", 0),
                        budget_accounting=sum(result.statuses.values()) == args.starts,
                    )
                )
            Path(args.output).write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )
            print(name, seed, flush=True)


if __name__ == "__main__":
    main()
