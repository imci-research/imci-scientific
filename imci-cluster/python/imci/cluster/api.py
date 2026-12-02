from dataclasses import dataclass
import operator

import numpy as np

from ._native import NativeModel


def _matrix(x, *, dim=None, allow_empty=False):
    a = np.asarray(x)
    if np.iscomplexobj(a) or (a.dtype.kind == "O" and
                               any(np.iscomplexobj(v) for v in a.flat)):
        raise ValueError("coordinates must be real")
    try:
        a = np.asarray(a, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("coordinates must be real numbers") from exc
    if a.ndim != 2 or a.shape[1] == 0 or (not allow_empty and a.shape[0] == 0):
        raise ValueError("expected a two-dimensional array with nonzero dimension")
    if dim is not None and a.shape[1] != dim:
        raise ValueError("inconsistent dimensions")
    if not np.isfinite(a).all():
        raise ValueError("coordinates must be finite")
    return a


def _positive(x, name):
    a = np.asarray(x)
    if a.ndim != 0 or np.iscomplexobj(a.item()):
        raise ValueError(f"{name} must be a real scalar")
    v = float(a.item())
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return v


def _integer(x, name, minimum, maximum=None):
    try:
        v = operator.index(x)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if v < minimum or (maximum is not None and v > maximum):
        raise ValueError(f"invalid {name}")
    return v


def _readonly(a):
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class ClusteringResult:
    labels: np.ndarray
    centers: np.ndarray
    endpoints: np.ndarray
    statuses: np.ndarray
    residuals: np.ndarray
    iterations: np.ndarray
    evaluations: np.ndarray

    @classmethod
    def _from_raw(cls, raw, dim):
        labels, centers, endpoints, statuses, residuals, iterations, evaluations = raw
        return cls(*map(_readonly, (
            np.asarray(labels, dtype=np.int64),
            np.asarray(centers, dtype=np.float64).reshape(-1, dim),
            np.asarray(endpoints, dtype=np.float64).reshape(-1, dim),
            np.asarray(statuses, dtype=str),
            np.asarray(residuals, dtype=np.float64),
            np.asarray(iterations, dtype=np.int64),
            np.asarray(evaluations, dtype=np.int64),
        )))


class QuantumPotential:
    """Equal-weight isotropic Gaussian quantum potential, without energy offset."""

    def __init__(self, centers, sigma, *, workers=0):
        x = _matrix(centers)
        self._dim = x.shape[1]
        self._native = NativeModel(x, _positive(sigma, "sigma"), _integer(workers, "workers", 0, 256))

    @property
    def dim(self):
        return self._dim

    def potential(self, X):
        x = _matrix(X, dim=self.dim, allow_empty=True)
        values, _ = self._native.evaluate(x, False)
        return np.asarray(values, dtype=np.float64)

    def evaluate(self, X):
        x = _matrix(X, dim=self.dim, allow_empty=True)
        values, gradients = self._native.evaluate(x, True)
        return np.asarray(values, dtype=np.float64), np.asarray(gradients, dtype=np.float64).reshape(-1, self.dim)

    def gradient(self, X):
        return self.evaluate(X)[1]


class QuantumClustering:
    """Cluster observations by descent in their Gaussian quantum potential."""

    def __init__(self, sigma, *, workers=0, grad_tol=1e-6, merge_tol=1e-2,
                 curvature_tol=1e-7, max_iter=500, device="cpu",
                 backend="auto", batch_size=4096):
        self.sigma = sigma
        self.workers = workers
        self.grad_tol = grad_tol
        self.merge_tol = merge_tol
        self.curvature_tol = curvature_tol
        self.max_iter = max_iter
        self.device = device
        self.backend = backend
        self.batch_size = batch_size

    def _config(self):
        return (_positive(self.grad_tol, "grad_tol"),
                _positive(self.merge_tol, "merge_tol"),
                _positive(self.curvature_tol, "curvature_tol"),
                _integer(self.max_iter, "max_iter", 1))

    def fit(self, X, y=None):
        config = self._config()
        x = _matrix(X)
        sigma = _positive(self.sigma, "sigma")
        batch_size = _integer(self.batch_size, "batch_size", 1)
        from ._cuda import choose_backend, fit_cuda
        workers = _integer(self.workers, "workers", 0, 256)
        backend, cp = choose_backend(self.device, self.backend, *x.shape,
                                     workers=workers, batch_size=batch_size, max_iter=config[3])
        p = QuantumPotential(x, sigma, workers=workers)
        if backend == "rust":
            raw, batch = p._native.fit(*config), None
        else:
            raw, batch = fit_cuda(cp, backend, x, sigma, batch_size, p._native, config)
        result = ClusteringResult._from_raw(raw, p.dim)
        self.backend_ = backend
        self.device_ = "cpu" if backend == "rust" else "cuda"
        self.batch_size_ = batch
        self._potential = p
        self._fit_config = config
        self.n_features_in_ = p.dim
        self.result_ = result
        self.labels_ = result.labels
        self.cluster_centers_ = result.centers
        self.convergence_ = result.statuses
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X, y).labels_

    def _fitted(self):
        if not hasattr(self, "_potential"):
            raise ValueError("QuantumClustering must be fitted first")
        return self._potential

    def predict(self, X, *, return_diagnostics=False):
        p = self._fitted()
        x = _matrix(X, dim=p.dim, allow_empty=True)
        result = ClusteringResult._from_raw(
            p._native.predict(x, self.result_.centers, *self._fit_config), p.dim
        )
        return result if return_diagnostics else result.labels

    def potential(self, X):
        return self._fitted().potential(X)

    def gradient(self, X):
        return self._fitted().gradient(X)

    def get_params(self, deep=True):
        return {key: getattr(self, key) for key in (
            "sigma", "workers", "grad_tol", "merge_tol", "curvature_tol", "max_iter",
            "device", "backend", "batch_size"
        )}

    def set_params(self, **params):
        if not params.keys() <= self.get_params().keys():
            raise ValueError("invalid parameter")
        for key, value in params.items():
            setattr(self, key, value)
        if params:
            for key in ("_potential", "_fit_config", "n_features_in_", "result_", "labels_",
                        "cluster_centers_", "convergence_", "device_", "backend_", "batch_size_"):
                self.__dict__.pop(key, None)
        return self
