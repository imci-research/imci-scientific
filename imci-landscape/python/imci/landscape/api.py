from __future__ import annotations
from dataclasses import dataclass, replace
import math
from collections import Counter
import numpy as np
from .expression import Expression
from .quantum import QuantumPotential


class Polynomial:
    """Sparse polynomial: each row of exponents specifies one monomial."""

    def __init__(self, coefficients, exponents):
        c = np.asarray(coefficients, dtype=np.float64)
        e = np.asarray(exponents)
        if c.ndim != 1 or e.ndim != 2 or e.shape[0] != c.size:
            raise ValueError(
                "coefficients must be 1D and exponents must be (terms, dimension)"
            )
        if not 1 <= c.size <= 4096 or not 1 <= e.shape[1] <= 16:
            raise ValueError("expected 1..4096 terms and 1..16 dimensions")
        if (
            e.dtype.kind not in "iu"
            or np.any(e < 0)
            or np.any(e > 32)
            or not np.isfinite(c).all()
        ):
            raise ValueError(
                "coefficients must be finite and exponents integers in 0..32"
            )
        self._coefficients = np.array(c, copy=True, order="C")
        self._exponents = np.array(e, dtype=np.uint32, copy=True, order="C")
        self._coefficients.flags.writeable = False
        self._exponents.flags.writeable = False

    @property
    def dimension(self):
        return self._exponents.shape[1]

    @classmethod
    def from_terms(cls, terms):
        """Construct from mapping exponent tuple -> coefficient."""
        return cls(list(terms.values()), list(terms.keys()))

    def evaluate(self, x):
        """Independent NumPy reference evaluator: value, gradient, Hessian."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.dimension,):
            raise ValueError("x must have shape (dimension,)")
        e = self._exponents.astype(np.int64)
        c = self._coefficients
        n = self.dimension

        def derivative(indices):
            powers = e.copy()
            coeff = c.copy()
            for i in indices:
                coeff *= powers[:, i]
                powers[:, i] -= 1
            keep = np.all(powers >= 0, axis=1)
            return float(np.sum(coeff[keep] * np.prod(x ** powers[keep], axis=1)))

        f = derivative(())
        g = np.array([derivative((i,)) for i in range(n)])
        h = np.array([[derivative((i, j)) for j in range(n)] for i in range(n)])
        return f, g, h


@dataclass(frozen=True)
class CriticalPoint:
    x: tuple[float, ...]
    value: float
    residual: float
    eigenvalues: tuple[float, ...]
    kind: str
    iterations: int
    hits: int = 1


@dataclass(frozen=True)
class SearchResult:
    points: tuple[CriticalPoint, ...]
    statuses: dict[str, int]
    starts: int
    dedup_tol: float
    backend: str

    @property
    def minima(self):
        return tuple(p for p in self.points if p.kind == "minimum")

    @property
    def maxima(self):
        return tuple(p for p in self.points if p.kind == "maximum")

    @property
    def saddles(self):
        return tuple(p for p in self.points if p.kind == "saddle")

    @property
    def degenerate(self):
        return tuple(p for p in self.points if p.kind == "degenerate")


def _reference_search(model, starts, grad_tol, eig_atol, eig_rtol, max_iter):
    """SciPy HYBR reference solver."""
    from scipy.optimize import root

    out = []
    for x0 in starts:

        def fun(x):
            return model.evaluate(x)[1]

        def jac(x):
            return model.evaluate(x)[2]

        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                r = root(
                    fun,
                    x0,
                    jac=jac,
                    method="hybr",
                    options={"maxfev": max_iter * (model.dimension + 1), "xtol": 1e-12},
                )
                f, g, h = model.evaluate(r.x)
                norm = float(np.linalg.norm(g))
                if not (
                    np.isfinite(f)
                    and np.isfinite(norm)
                    and np.isfinite(h).all()
                    and np.isfinite(r.x).all()
                ):
                    out.append(("nonfinite", None))
                    continue
                if norm > grad_tol:
                    out.append(("residual_failure", None))
                    continue
                vals = np.linalg.eigvalsh(h)
                cutoff = eig_atol + eig_rtol * np.max(np.abs(vals))
                kind = (
                    "degenerate"
                    if np.any(np.abs(vals) <= cutoff)
                    else "minimum"
                    if np.all(vals > cutoff)
                    else "maximum"
                    if np.all(vals < -cutoff)
                    else "saddle"
                )
                # SciPy hybr provides function evaluations, not comparable Newton iterations.
                out.append(
                    ("converged", (r.x.tolist(), f, norm, vals.tolist(), kind, -1))
                )
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError):
            out.append(("numerical_failure", None))
    return out


def _normalized_model(model: Polynomial):
    """Normalize nonconstant coefficients; keep original additive offset separate.

    Return the normalized model, positive scale and constant offset. Constant
    polynomials are returned unchanged; their stationary sets are not isolated.
    """
    nonconstant = np.any(model._exponents != 0, axis=1)
    active = nonconstant & (model._coefficients != 0)
    if not np.any(active):
        return model, 1.0, 0.0
    coefficients = model._coefficients[active]
    scale = float(np.max(np.abs(coefficients)))
    with np.errstate(under="ignore"):
        normalized = coefficients / scale
    if np.any(normalized == 0):
        raise ValueError(
            "coefficient normalization underflow; use absolute mode or rescale the model"
        )
    offset = math.fsum(float(c) for c in model._coefficients[~nonconstant])
    return Polynomial(normalized, model._exponents[active]), scale, offset


def critical_points(
    model: Polynomial | Expression | QuantumPotential,
    starts,
    *,
    grad_tol=1e-10,
    eig_atol=1e-7,
    eig_rtol=1e-10,
    dedup_tol=1e-5,
    max_iter=100,
    workers=0,
    backend="rust",
    tolerance_mode="normalized",
    x_tol=None,
    method="newton",
) -> SearchResult:
    """Discover approximate stationary points from explicit starts (not bounds).

    In normalized mode (default), gradient and absolute eigenvalue tolerances
    refer to the polynomial divided by its largest nonconstant coefficient
    magnitude. For expressions, use the explicitly supplied scale (default 1).
    Quantum potentials are dimensionless and use their native value scale.
    Polynomial constant offsets do not enter the solver. Reported values,
    residuals and Hessian eigenvalues are in the original potential's units.
    Classification and representative selection use the normalized problem.
    Use tolerance_mode="absolute" to apply tolerances in input units.
    Deduplication remains an absolute Euclidean distance test in input units.
    Optional x_tol (Rust only) also requires the undamped Newton correction
    norm to be at most x_tol, in original coordinate units. Singular or
    nonfinite corrections at a gradient-qualified point return
    uncertain_convergence; unresolved correction after exhaustion or stall
    returns spatial_tolerance_failure. This is a local heuristic, not a
    certified bound. None disables the correction test.
    method selects damped Newton, dogleg, or regularized trust-region iteration.
    Neither mode guarantees spatial accuracy, isolation or completeness.
    """
    if not isinstance(model, (Polynomial, Expression, QuantumPotential)):
        raise TypeError("model must be a Polynomial, Expression or QuantumPotential")
    if tolerance_mode not in ("normalized", "absolute"):
        raise ValueError("tolerance_mode must be 'normalized' or 'absolute'")
    opts = dict(
        grad_tol=grad_tol,
        eig_atol=eig_atol,
        eig_rtol=eig_rtol,
        dedup_tol=dedup_tol,
        max_iter=max_iter,
        workers=workers,
        backend=backend,
        x_tol=x_tol,
        method=method,
    )
    if tolerance_mode == "absolute" or isinstance(model, QuantumPotential):
        return _critical_points_absolute(model, starts, **opts)
    if isinstance(model, Expression):
        scale, offset = model.scale, 0.0
        result = _critical_points_absolute(
            model, starts, expression_scale=scale, **opts
        )
    else:
        p, scale, offset = _normalized_model(model)
        result = _critical_points_absolute(p, starts, **opts)
    points = []
    for q in result.points:
        value = q.value * scale + offset
        residual = q.residual * scale
        eigenvalues = tuple(v * scale for v in q.eigenvalues)
        if not all(math.isfinite(v) for v in (value, residual, *eigenvalues)):
            raise FloatingPointError("nonfinite result in original potential units")
        points.append(
            replace(q, value=value, residual=residual, eigenvalues=eigenvalues)
        )
    return replace(result, points=tuple(points))


def _critical_points_absolute(
    model: Polynomial | Expression | QuantumPotential,
    starts,
    *,
    grad_tol=1e-10,
    eig_atol=1e-7,
    eig_rtol=1e-10,
    dedup_tol=1e-5,
    max_iter=100,
    workers=0,
    backend="rust",
    x_tol=None,
    method="newton",
    expression_scale=1.0,
) -> SearchResult:
    """Discover stationary points from explicit starts. Starts are not bounds.

    Residual is the absolute L2 norm of the gradient. Deduplication is greedy
    in ascending residual order using absolute Euclidean distance. Neither
    convergence nor deduplication establishes completeness or certification.
    workers=0 uses Rayon's default pool; reference is always serial.
    """
    if not isinstance(model, (Polynomial, Expression, QuantumPotential)):
        raise TypeError("model must be a Polynomial, Expression or QuantumPotential")
    x = np.asarray(starts, dtype=np.float64, order="C")
    if x.ndim != 2 or x.shape[1] != model.dimension or not np.isfinite(x).all():
        raise ValueError("starts must be finite and have shape (n_starts, dimension)")
    if (
        not all(np.isfinite(v) for v in (grad_tol, eig_atol, eig_rtol, dedup_tol))
        or grad_tol <= 0
        or dedup_tol <= 0
        or min(eig_atol, eig_rtol) < 0
    ):
        raise ValueError("invalid tolerances")
    if (
        not isinstance(max_iter, int)
        or isinstance(max_iter, bool)
        or max_iter <= 0
        or not isinstance(workers, int)
        or isinstance(workers, bool)
        or not 0 <= workers <= 256
    ):
        raise ValueError("invalid max_iter or workers")
    if x_tol is not None:
        if (
            not isinstance(x_tol, (int, float, np.integer, np.floating))
            or isinstance(x_tol, (bool, np.bool_))
            or not np.isfinite(x_tol)
            or x_tol <= 0
        ):
            raise ValueError("x_tol must be finite and positive or None")
        if backend != "rust":
            raise ValueError("x_tol is currently supported only by the Rust backend")
    if method not in ("newton", "dogleg", "regularized"):
        raise ValueError("invalid method")
    if method != "newton" and backend != "rust":
        raise ValueError("trust-region methods require the Rust backend")
    if isinstance(model, (Expression, QuantumPotential)) and backend != "rust":
        raise ValueError("expressions and quantum potentials require the Rust backend")
    if backend == "rust":
        try:
            from . import _native
        except ImportError as exc:
            raise ImportError(
                "Native IMCI extension unavailable; run maturin develop --release. Use backend='reference' explicitly for SciPy validation."
            ) from exc
        if isinstance(model, Expression):
            raw_points, statuses = _native.search_expression(
                model.dimension,
                list(model._code),
                expression_scale,
                x,
                grad_tol,
                eig_atol,
                eig_rtol,
                max_iter,
                workers,
                dedup_tol,
                x_tol,
                method,
            )
        elif isinstance(model, QuantumPotential):
            raw_points, statuses = _native.search_quantum(
                model._centers,
                model.sigma,
                x,
                grad_tol,
                eig_atol,
                eig_rtol,
                max_iter,
                workers,
                dedup_tol,
                x_tol,
                method,
            )
        else:
            raw_points, statuses = _native.search_aggregated(
                model._coefficients,
                model._exponents,
                x,
                grad_tol,
                eig_atol,
                eig_rtol,
                max_iter,
                workers,
                dedup_tol,
                x_tol,
                method,
            )
        points = tuple(
            CriticalPoint(tuple(a), f, r, tuple(e), k, it, hits)
            for a, f, r, e, k, it, hits in raw_points
        )
        return SearchResult(points, statuses, len(x), dedup_tol, backend)
    elif backend == "reference":
        if workers not in (0, 1):
            raise ValueError("reference backend is serial")
        raw = _reference_search(model, x, grad_tol, eig_atol, eig_rtol, max_iter)
    else:
        raise ValueError("backend must be 'rust' or 'reference'")
    return _aggregate_raw(raw, len(x), dedup_tol, backend)


def _aggregate_raw(raw, starts, dedup_tol, backend):
    """Greedy aggregation of per-start outcomes in Python."""
    from dataclasses import replace

    statuses = dict(Counter(status for status, _ in raw))
    candidates = [
        CriticalPoint(tuple(a), f, r, tuple(e), k, it)
        for _, v in raw
        if v is not None
        for a, f, r, e, k, it in [v]
    ]
    candidates.sort(key=lambda p: (p.residual, p.x))
    points = []
    for p in candidates:
        for i, q in enumerate(points):
            if np.linalg.norm(np.subtract(p.x, q.x)) <= dedup_tol:
                points[i] = replace(q, hits=q.hits + 1)
                break
        else:
            points.append(p)
    points.sort(key=lambda p: p.x)
    return SearchResult(tuple(points), statuses, starts, dedup_tol, backend)
