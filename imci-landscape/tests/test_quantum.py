import importlib.util
import math

import numpy as np
import pytest

from imci.landscape import QuantumPotential, critical_points, discover_critical_points

native = pytest.mark.skipif(
    importlib.util.find_spec("imci.landscape._native") is None,
    reason="native extension not built",
)


@pytest.mark.parametrize(
    "centers,sigma",
    [
        ([], 1),
        ([[1]], 0),
        ([[1]], -1),
        ([[1]], float("inf")),
        ([[1]], 1e-200),
        ([[1]], 1e200),
        ([[float("nan")]], 1),
        (np.zeros((1, 17)), 1),
        (np.zeros((4097, 1)), 1),
    ],
)
def test_invalid_parameters(centers, sigma):
    with pytest.raises(ValueError):
        QuantumPotential(centers, sigma)


def test_reference_rejected():
    with pytest.raises(ValueError, match="Rust backend"):
        critical_points(QuantumPotential([[0]], 1), [[1]], backend="reference")


@native
@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0])
def test_single_center(sigma):
    q = QuantumPotential([[1.0, -2.0]], sigma)
    for x in ([1.0, -2.0], [2.0, 3.0], [1001.0, -2.0]):
        t = (np.asarray(x) - [1.0, -2.0]) / sigma
        f, g, h = q.evaluate(x)
        np.testing.assert_allclose(f, np.dot(t, t) / 2)
        np.testing.assert_allclose(g, t / sigma)
        np.testing.assert_allclose(h, np.eye(2) / sigma**2)


@native
@pytest.mark.parametrize("a", [0.5, 1.0, 1.5])
@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0])
def test_pair_analytic(a, sigma):
    q = QuantumPotential([[-a * sigma, 0.0], [a * sigma, 0.0]], sigma)
    for x, y in [(0.0, 0.0), (0.3, -0.2), (1.2, 2.0), (-1.5, 0.9), (50.0, -50.0)]:
        t = math.tanh(a * x)
        s = 1 - t * t
        f = (x * x + y * y + a * a) / 2 - a * x * t
        g = np.array([x - a * t - a * a * x * s, y]) / sigma
        h = np.diag([1 - 2 * a * a * s + 2 * a**3 * x * s * t, 1.0]) / sigma**2
        actual = q.evaluate([x * sigma, y * sigma])
        for got, want in zip(actual, (f, g, h)):
            np.testing.assert_allclose(got, want, atol=2e-10, rtol=2e-12)


@native
@pytest.mark.parametrize("method", ["newton", "dogleg", "regularized"])
def test_pair_search(method):
    q = QuantumPotential([[-1.0, 0.0], [1.0, 0.0]], 1.0)
    result = critical_points(
        q, [[-1.3, 0.0], [0.0, 0.0], [1.3, 0.0]], x_tol=1e-8, method=method
    )
    assert result.statuses == {"converged": 3}
    assert [p.kind for p in result.points] == ["minimum", "saddle", "minimum"]
    for p in result.points:
        f, g, h = q.evaluate(p.x)
        assert np.linalg.norm(g) <= 1e-10
        np.testing.assert_allclose(p.eigenvalues, np.linalg.eigvalsh(h), atol=1e-12)


@native
def test_adaptive_quantum():
    q = QuantumPotential([[-1.0, 0.0], [1.0, 0.0]], 1.0)
    result = discover_critical_points(
        q, [[-3, 3], [-3, 3]], budget=128, seed=42, x_tol=1e-8
    )
    assert len(result.points) == 3
    assert sum(result.statuses.values()) == 128
    assert sum(p.hits for p in result.points) == result.statuses["converged"]


@native
@pytest.mark.parametrize("y", [50.0, 1e6, 1e8, -1e8])
def test_pair_transverse_far_field(y):
    q = QuantumPotential([[-1.0, 0.0], [1.0, 0.0]], 1.0)
    x = 0.3
    t = math.tanh(x)
    s = 1 - t * t
    _, g, h = q.evaluate([x, y])
    np.testing.assert_allclose(g, [x - t - x * s, y], rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(
        h, np.diag([1 - 2 * s + 2 * x * s * t, 1.0]), rtol=2e-12, atol=2e-12
    )
