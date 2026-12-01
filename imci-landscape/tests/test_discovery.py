import importlib.util
import numpy as np
import pytest

from imci.landscape import Polynomial, discover_critical_points
from imci.landscape.discovery import _proposals


@pytest.mark.parametrize("bounds", [[[0, 0]], [[1, -1]], [[0, np.inf]], [0, 1]])
def test_invalid_bounds(bounds):
    with pytest.raises(ValueError, match="bounds"):
        discover_critical_points(Polynomial.from_terms({(2,): 1.0}), bounds)


@pytest.mark.parametrize("budget", [0, -1, True, 2.5])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match="budget"):
        discover_critical_points(
            Polynomial.from_terms({(2,): 1.0}), [[-1, 1]], budget=budget
        )


def test_empty_pilot_proposals():
    p = _proposals(
        [], np.array([-1.0, -2.0]), np.array([2.0, 4.0]), 20, np.random.default_rng(42)
    )
    assert p.shape == (20, 2)
    assert np.all((p >= 0) & (p <= 1))


@pytest.mark.parametrize("budget", [1, 3, 4, 17, 64])
def test_budget_accounting(budget):
    p = Polynomial.from_terms({(2,): 1.0})
    options = dict(budget=budget, backend="reference", seed=42)
    a = discover_critical_points(p, [[-2, 2]], **options)
    b = discover_critical_points(p, [[-2, 2]], **options)
    assert a == b
    assert a.starts == budget
    assert a.statuses == {"converged": budget}
    assert len(a.points) == 1 and a.points[0].hits == budget


def test_bounds_restrict_starts_not_roots():
    p = Polynomial.from_terms({(2,): 1.0, (1,): -6.0})
    r = discover_critical_points(p, [[-1, 1]], budget=8, backend="reference")
    assert len(r.points) == 1
    assert r.points[0].x == (3.0,)


@pytest.mark.skipif(
    importlib.util.find_spec("imci.landscape._native") is None,
    reason="native extension not built",
)
def test_close_root_discovery():
    p = Polynomial.from_terms({(4, 0): 1.0, (2, 0): -2e-6, (0, 2): 1.0})
    r = discover_critical_points(p, [[-2, 2], [-2, 2]], budget=128, seed=42, x_tol=1e-8)
    assert r.statuses == {"converged": 128}
    assert [q.kind for q in r.points] == ["minimum", "saddle", "minimum"]
    np.testing.assert_allclose(
        [q.x for q in r.points], [[-0.001, 0], [0, 0], [0.001, 0]], atol=1e-8, rtol=0
    )
