import importlib.util
import numpy as np
import pytest
from imci.landscape import Polynomial, critical_points

backends = [
    "reference",
    pytest.param(
        "rust",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("imci.landscape._native") is None,
            reason="native extension not built",
        ),
    ),
]


@pytest.mark.parametrize("backend", backends)
def test_double_well(backend):
    p = Polynomial.from_terms({(4, 0): 1, (2, 0): -2, (0, 2): 1})
    starts = np.array([[-1.2, 0.5], [1.2, 0.5], [0.0, 0.0], [-1.1, 0.2]])
    r = critical_points(p, starts, backend=backend)
    assert len(r.minima) == 2 and len(r.saddles) == 1 and len(r.maxima) == 0
    assert sum(q.hits for q in r.points) == 4
    assert r.statuses == {"converged": 4}
    np.testing.assert_allclose(
        [q.x for q in r.points], [[-1, 0], [0, 0], [1, 0]], atol=1e-8
    )
    for q in r.points:
        f, g, h = p.evaluate(q.x)
        np.testing.assert_allclose(q.eigenvalues, np.linalg.eigvalsh(h), atol=1e-8)
        assert np.linalg.norm(g) <= 1e-10
        assert abs(f - q.value) < 1e-10


@pytest.mark.parametrize("backend", backends)
def test_four_wells(backend):
    p = Polynomial.from_terms({(4, 0): 1, (2, 0): -2, (0, 4): 1, (0, 2): -2})
    starts = np.array([(a, b) for a in [-1.2, 0, 1.2] for b in [-1.2, 0, 1.2]])
    r = critical_points(p, starts, backend=backend)
    assert (len(r.minima), len(r.maxima), len(r.saddles)) == (4, 1, 4)
    assert len(r.points) == 9


@pytest.mark.parametrize("backend", backends)
def test_degenerate(backend):
    r = critical_points(Polynomial.from_terms({(4,): 1}), [[0]], backend=backend)
    assert len(r.degenerate) == 1


@pytest.mark.parametrize("backend", backends)
def test_no_stationary_point(backend):
    r = critical_points(Polynomial.from_terms({(1,): 1}), [[0], [1]], backend=backend)
    assert not r.points and sum(r.statuses.values()) == 2


@pytest.mark.parametrize("backend", backends)
def test_empty(backend):
    r = critical_points(
        Polynomial.from_terms({(2,): 1}), np.empty((0, 1)), backend=backend
    )
    assert r.points == () and r.statuses == {}


def test_analytic_derivatives():
    p = Polynomial.from_terms({(1, 1): 3, (2, 0): 2, (0, 1): 4})
    f, g, h = p.evaluate([0, 0])
    assert f == 0
    np.testing.assert_array_equal(g, [0, 4])
    np.testing.assert_array_equal(h, [[4, 3], [3, 0]])


@pytest.mark.parametrize("bad", [[[-1]], [[1.5]], [[33]]])
def test_bad_exponents(bad):
    with pytest.raises(ValueError):
        Polynomial([1], bad)


def test_invalid_starts():
    with pytest.raises(ValueError):
        critical_points(Polynomial.from_terms({(2,): 1}), [[float("nan")]])


@pytest.mark.skipif(
    importlib.util.find_spec("imci.landscape._native") is None,
    reason="native extension not built",
)
def test_parallel_determinism():
    p = Polynomial.from_terms({(4, 0): 1, (2, 0): -2, (0, 4): 1, (0, 2): -2})
    x = np.random.default_rng(42).uniform(-2, 2, (100, 2))
    assert critical_points(p, x, workers=1) == critical_points(p, x, workers=4)


@pytest.mark.skipif(
    importlib.util.find_spec("imci.landscape._native") is None,
    reason="native extension not built",
)
@pytest.mark.parametrize("workers", [1, 4, 0])
@pytest.mark.parametrize(
    "case", ["four_wells", "coupled", "degenerate", "no_root", "empty"]
)
def test_native_aggregation_matches_python(workers, case):
    from imci.landscape import _native
    from imci.landscape.api import _aggregate_raw

    models = {
        "four_wells": {(4, 0): 1, (2, 0): -2, (0, 4): 1, (0, 2): -2},
        "coupled": {(4, 0): 1, (2, 0): -2, (0, 4): 1, (0, 2): -2, (1, 1): 0.3},
        "degenerate": {(4, 0): 1, (0, 2): 1},
        "no_root": {(1, 0): 1},
        "empty": {(2, 0): 1, (0, 2): 1},
    }
    p = Polynomial.from_terms(models[case])
    x = (
        np.empty((0, 2))
        if case == "empty"
        else np.random.default_rng(42).uniform(-2, 2, (256, 2))
    )
    for tol in (1e-5, 0.1):
        raw = _native.search(
            p._coefficients, p._exponents, x, 1e-10, 1e-7, 1e-10, 100, workers
        )
        expected = _aggregate_raw(raw, len(x), tol, "rust")
        actual = critical_points(
            p, x, workers=workers, dedup_tol=tol, tolerance_mode="absolute"
        )
        assert actual == expected
        assert sum(actual.statuses.values()) == len(x)
        assert sum(q.hits for q in actual.points) == actual.statuses.get("converged", 0)


def test_greedy_aggregation_not_transitive():
    from imci.landscape.api import _aggregate_raw

    raw = [
        ("converged", ([x], x, r, [1.0], "minimum", i))
        for i, (x, r) in enumerate([(1.5, 0.2), (0.75, 0.1), (0.0, 0.0)])
    ]
    result = _aggregate_raw(raw, 3, 1.0, "rust")
    assert [(p.x, p.hits) for p in result.points] == [((0.0,), 2), ((1.5,), 1)]


@pytest.mark.parametrize("backend", backends)
@pytest.mark.parametrize("scale", [1e-12, 1e-8, 1.0, 1e8, 1e12])
def test_normalized_scaling(backend, scale):
    p = Polynomial.from_terms({(4, 0): scale, (2, 0): -2 * scale, (0, 2): scale})
    x = np.array([[-1.3, 0.5], [1.3, 0.5], [0.0, 0.0], [-1.1, 0.2]])
    r = critical_points(p, x, backend=backend)
    assert r.statuses == {"converged": 4}
    assert [q.kind for q in r.points] == ["minimum", "saddle", "minimum"]
    np.testing.assert_allclose(
        [q.x for q in r.points], [[-1, 0], [0, 0], [1, 0]], atol=1e-9
    )
    np.testing.assert_allclose(
        [q.value / scale for q in r.points], [-1, 0, -1], atol=1e-9
    )
    np.testing.assert_allclose(
        [np.array(q.eigenvalues) / scale for q in r.points],
        [[2, 8], [-4, 2], [2, 8]],
        atol=1e-8,
    )
    for q in r.points:
        assert q.residual / scale <= 2e-10


@pytest.mark.parametrize("backend", backends)
def test_constant_offset_invariance(backend):
    starts = np.array([[-1.3, 0.5], [1.3, 0.5], [0.0, 0.0]])
    base = Polynomial.from_terms({(4, 0): 1, (2, 0): -2, (0, 2): 1})
    shifted = Polynomial.from_terms({(4, 0): 1, (2, 0): -2, (0, 2): 1, (0, 0): 1e100})
    a = critical_points(base, starts, backend=backend)
    b = critical_points(shifted, starts, backend=backend)
    assert a.statuses == b.statuses
    assert [q.x for q in a.points] == [q.x for q in b.points]
    assert [q.kind for q in a.points] == [q.kind for q in b.points]
    assert [q.eigenvalues for q in a.points] == [q.eigenvalues for q in b.points]
    assert all(q.value == 1e100 for q in b.points)


@pytest.mark.parametrize("backend", backends)
def test_constant_polynomial(backend):
    r = critical_points(Polynomial.from_terms({(0,): 1e-12}), [[0.0]], backend=backend)
    assert len(r.degenerate) == 1 and r.points[0].value == 1e-12


@pytest.mark.parametrize("backend", backends)
def test_invalid_tolerance_mode(backend):
    with pytest.raises(ValueError):
        critical_points(
            Polynomial.from_terms({(2,): 1.0}),
            [[0.0]],
            backend=backend,
            tolerance_mode="unknown",
        )


@pytest.mark.skipif(
    importlib.util.find_spec("imci.landscape._native") is None,
    reason="native extension not built",
)
def test_absolute_and_normalized_stopping():
    p = Polynomial.from_terms({(4, 0): 1e-12, (2, 0): -2e-12, (0, 2): 1e-12})
    x = np.array([[0.7, 0.3]])
    old = critical_points(p, x, tolerance_mode="absolute")
    new = critical_points(p, x)
    assert old.points[0].x == (0.7, 0.3)
    np.testing.assert_allclose(new.points[0].x, [1.0, 0.0], atol=1e-8)


@pytest.mark.parametrize(
    "bad", [0.0, -1.0, float("nan"), float("inf"), True, "invalid"]
)
def test_invalid_x_tol(bad):
    with pytest.raises(ValueError, match="x_tol"):
        critical_points(Polynomial.from_terms({(2,): 1.0}), [[0.0]], x_tol=bad)


def test_reference_rejects_spatial_mode():
    with pytest.raises(ValueError, match="Rust backend"):
        critical_points(
            Polynomial.from_terms({(2,): 1.0}), [[0.0]], backend="reference", x_tol=1e-8
        )


native_only = pytest.mark.skipif(
    importlib.util.find_spec("imci.landscape._native") is None,
    reason="native extension not built",
)


@native_only
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_spatial_correction_close_roots(scale):
    from imci.landscape import _native
    from imci.landscape.api import _normalized_model

    a = 0.001
    p = Polynomial.from_terms(
        {(4, 0): scale, (2, 0): -2 * a * a * scale, (0, 2): scale}
    )
    starts = np.array([[-a - 1e-5, 0.0], [2e-5, 0.0], [a + 1e-5, 0.0]])
    legacy = critical_points(p, starts)
    assert (
        max(
            abs(q.x[0] - min([-a, 0.0, a], key=lambda t: abs(t - q.x[0])))
            for q in legacy.points
        )
        > 1e-6
    )
    r = critical_points(p, starts, x_tol=1e-8)
    assert r.statuses == {"converged": 3}
    assert [q.kind for q in r.points] == ["minimum", "saddle", "minimum"]
    np.testing.assert_allclose(
        [q.x for q in r.points],
        [[-a, 0.0], [0.0, 0.0], [a, 0.0]],
        atol=1.1e-8,
        rtol=0.0,
    )
    model, _, _ = _normalized_model(p)
    raw = _native.search(
        model._coefficients, model._exponents, starts, 1e-10, 1e-7, 1e-10, 100, 0, 1e-8
    )
    assert all(s == "converged" for s, v in raw)
    for _, v in raw:
        _, g, h = model.evaluate(v[0])
        assert np.linalg.norm(np.linalg.solve(h, g)) <= 1.00001e-8


@native_only
def test_spatial_mode_singular_root():
    p = Polynomial.from_terms({(4,): 1.0})
    assert critical_points(p, [[0.0]]).statuses == {"converged": 1}
    r = critical_points(p, [[0.0]], x_tol=1e-8)
    assert r.statuses == {"uncertain_convergence": 1} and not r.points


@native_only
def test_spatial_mode_exhaustion():
    p = Polynomial.from_terms({(4,): 1.0, (2,): -2e-6})
    r = critical_points(p, [[0.00101]], x_tol=1e-16, max_iter=1)
    assert r.statuses == {"spatial_tolerance_failure": 1} and not r.points


@native_only
def test_spatial_mode_parallel_and_raw_parity():
    from imci.landscape import _native
    from imci.landscape.api import _aggregate_raw

    p = Polynomial.from_terms({(4, 0): 1.0, (2, 0): -2e-6, (0, 2): 1.0})
    x = np.random.default_rng(42).uniform(-2, 2, (256, 2))
    a = critical_points(p, x, workers=1, x_tol=1e-8, tolerance_mode="absolute")
    b = critical_points(p, x, workers=4, x_tol=1e-8, tolerance_mode="absolute")
    raw = _native.search(
        p._coefficients, p._exponents, x, 1e-10, 1e-7, 1e-10, 100, 4, 1e-8
    )
    assert a == b == _aggregate_raw(raw, len(x), 1e-5, "rust")


def test_invalid_method():
    with pytest.raises(ValueError, match="method"):
        critical_points(Polynomial.from_terms({(2,): 1.0}), [[0.0]], method="unknown")


def test_reference_rejects_trust_region():
    with pytest.raises(ValueError, match="Rust backend"):
        critical_points(
            Polynomial.from_terms({(2,): 1.0}),
            [[0.0]],
            backend="reference",
            method="dogleg",
        )


@native_only
@pytest.mark.parametrize("method", ["dogleg", "regularized"])
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_trust_region_stationary_types(method, scale):
    p = Polynomial.from_terms(
        {(4, 0): scale, (2, 0): -2 * scale, (0, 4): scale, (0, 2): -2 * scale}
    )
    starts = np.array([(a, b) for a in [-1.2, 0.0, 1.2] for b in [-1.2, 0.0, 1.2]])
    r = critical_points(p, starts, method=method, x_tol=1e-8)
    assert r.statuses == {"converged": 9}
    assert (len(r.minima), len(r.maxima), len(r.saddles)) == (4, 1, 4)
    for q in r.points:
        assert np.linalg.norm(p.evaluate(q.x)[1]) / scale <= 2.01e-10


@native_only
@pytest.mark.parametrize("method", ["dogleg", "regularized"])
def test_trust_region_no_root(method):
    # g=x^2+1 has a nonzero minimum residual at x=0.
    p = Polynomial.from_terms({(3,): 1.0 / 3.0, (1,): 1.0})
    r = critical_points(p, [[0.0]], method=method)
    assert not r.points
    assert r.statuses == {"trust_region_stalled": 1}


@native_only
@pytest.mark.parametrize("method", ["dogleg", "regularized"])
def test_trust_region_parallel_parity(method):
    from imci.landscape import _native
    from imci.landscape.api import _aggregate_raw

    p = Polynomial.from_terms(
        {(4, 0): 1.0, (2, 0): -2.0, (0, 4): 1.0, (0, 2): -2.0, (2, 2): 1.0}
    )
    starts = np.random.default_rng(42).uniform(-2, 2, (128, 2))
    opts = dict(method=method, x_tol=1e-8, tolerance_mode="absolute")
    a = critical_points(p, starts, workers=1, **opts)
    b = critical_points(p, starts, workers=4, **opts)
    raw = _native.search(
        p._coefficients, p._exponents, starts, 1e-10, 1e-7, 1e-10, 100, 4, 1e-8, method
    )
    assert a == b == _aggregate_raw(raw, len(starts), 1e-5, "rust")


@native_only
@pytest.mark.parametrize("method", ["dogleg", "regularized"])
def test_trust_region_spatial_correction(method):
    p = Polynomial.from_terms({(4, 0): 1.0, (2, 0): -2e-6, (0, 2): 1.0})
    starts = [[-0.00101, 0.0], [2e-5, 0.0], [0.00101, 0.0]]
    r = critical_points(p, starts, method=method, x_tol=1e-8)
    assert r.statuses == {"converged": 3}
    np.testing.assert_allclose(
        [q.x for q in r.points],
        [[-0.001, 0.0], [0.0, 0.0], [0.001, 0.0]],
        atol=1.1e-8,
        rtol=0.0,
    )
