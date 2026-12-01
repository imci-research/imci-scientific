"""Equal-bandwidth Gaussian quantum potentials."""

import math

import numpy as np


class QuantumPotential:
    """Potential sum(w_i u_i) / sum(w_i), with u_i = ||x-c_i||^2/(2 sigma^2).

    The weights w_i = exp(-u_i) are evaluated relative to their largest value.
    The additive energy constant is omitted; all centers have equal weight.
    """

    def __init__(self, centers, sigma):
        centers = np.asarray(centers, dtype=np.float64)
        if (
            centers.ndim != 2
            or not 1 <= centers.shape[0] <= 4096
            or not 1 <= centers.shape[1] <= 16
            or not np.isfinite(centers).all()
        ):
            raise ValueError("expected finite centers with shape (1..4096, 1..16)")
        sigma = float(sigma)
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("invalid bandwidth")
        inv = 1.0 / sigma
        if not math.isfinite(inv * inv) or inv * inv == 0.0:
            raise ValueError("invalid bandwidth")
        self._centers = np.array(centers, dtype=np.float64, order="C", copy=True)
        self._centers.flags.writeable = False
        self._sigma = sigma

    @property
    def dimension(self):
        return self._centers.shape[1]

    @property
    def sigma(self):
        return self._sigma

    def evaluate(self, x):
        """Return value, gradient and Hessian in input coordinate units."""
        from . import _native

        x = np.asarray(x, dtype=np.float64)
        if x.shape != (self.dimension,) or not np.isfinite(x).all():
            raise ValueError("invalid coordinates")
        f, g, h = _native.evaluate_quantum(self._centers, self.sigma, x)
        if not (math.isfinite(f) and np.isfinite(g).all() and np.isfinite(h).all()):
            raise FloatingPointError("nonfinite quantum potential evaluation")
        return f, np.asarray(g), np.asarray(h)
