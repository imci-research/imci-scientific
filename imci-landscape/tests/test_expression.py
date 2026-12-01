import importlib.util
import math

import numpy as np
import pytest

from imci.landscape import Expression, critical_points, discover_critical_points

native = pytest.mark.skipif(
    importlib.util.find_spec("imci.landscape._native") is None,
    reason="native extension not built",
)


@pytest.mark.parametrize(
    "source",
    [
        "x.real",
        "x[0]",
        "unknown(x)",
        '__import__("os")',
        "x**0.5",
        "x**33",
        "x**y",
        "True",
        "1e999",
        "exp(x, x)",
        "x if x else y",
        "x // 2",
    ],
)
def test_unsupported_syntax(source):
    with pytest.raises(ValueError):
        Expression(source, ["x", "y"])


@pytest.mark.parametrize("names", [[], ["x", "x"], ["exp"], ["x-y"], "xy"])
def test_invalid_variables(names):
    with pytest.raises(ValueError):
        Expression("x", names)


def test_reference_backend_rejected():
    with pytest.raises(ValueError, match="Rust backend"):
        critical_points(Expression("x*x", ["x"]), [[1.0]], backend="reference")


@native
def test_product_chain_rule():
    model = Expression(
        "exp(x*y) + sin(x) - cos(y) + log(1+x**2) + 1/(1+y**2)", ["x", "y"]
    )
    for x, y in [(0.0, 0.0), (0.2, -0.3), (-0.8, 1.1)]:
        e = math.exp(x * y)
        f = e + math.sin(x) - math.cos(y) + math.log(1 + x * x) + 1 / (1 + y * y)
        g = [
            y * e + math.cos(x) + 2 * x / (1 + x * x),
            x * e + math.sin(y) - 2 * y / (1 + y * y) ** 2,
        ]
        h = [
            [
                y * y * e - math.sin(x) + 2 * (1 - x * x) / (1 + x * x) ** 2,
                (1 + x * y) * e,
            ],
            [
                (1 + x * y) * e,
                x * x * e
                + math.cos(y)
                - 2 / (1 + y * y) ** 2
                + 8 * y * y / (1 + y * y) ** 3,
            ],
        ]
        value, gradient, hessian = model.evaluate([x, y])
        np.testing.assert_allclose(value, f, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(gradient, g, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(hessian, h, rtol=1e-13, atol=1e-13)


@native
@pytest.mark.parametrize("power", [0, 1, 2, 3, 4, 32])
def test_powers_at_zero(power):
    f, g, h = Expression(f"x**{power}", ["x"]).evaluate([0.0])
    assert f == (1.0 if power == 0 else 0.0)
    assert g[0] == (1.0 if power == 1 else 0.0)
    assert h[0, 0] == (2.0 if power == 2 else 0.0)


@native
@pytest.mark.parametrize("method", ["newton", "dogleg", "regularized"])
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_scaled_gaussian(method, scale):
    model = Expression(f"{scale}*(x*x + 2*exp(-x*x) + y*y)", ["x", "y"], scale=scale)
    a = math.sqrt(math.log(2.0))
    result = critical_points(
        model, [[-0.9, 0.2], [0.0, 0.0], [0.9, -0.2]], method=method, x_tol=1e-8
    )
    assert result.statuses == {"converged": 3}
    assert [p.kind for p in result.points] == ["minimum", "saddle", "minimum"]
    np.testing.assert_allclose(
        [p.x for p in result.points], [[-a, 0], [0, 0], [a, 0]], atol=1e-8
    )
    for p in result.points:
        f, g, h = model.evaluate(p.x)
        np.testing.assert_allclose(p.value / scale, f / scale, atol=1e-12)
        np.testing.assert_allclose(
            np.array(p.eigenvalues) / scale, np.linalg.eigvalsh(h / scale), atol=1e-12
        )
        np.testing.assert_allclose(
            p.residual / scale, np.linalg.norm(g / scale), atol=1e-12
        )


@native
def test_invalid_domain():
    model = Expression("log(x)", ["x"])
    with pytest.raises(FloatingPointError):
        model.evaluate([-1.0])
    assert critical_points(model, [[-1.0]]).statuses == {"nonfinite": 1}


@native
def test_adaptive_expression():
    model = Expression("x*x+2*exp(-x*x)+y*y", ["x", "y"])
    r = discover_critical_points(
        model, [[-2, 2], [-2, 2]], budget=128, seed=42, x_tol=1e-8
    )
    assert len(r.minima) == 2 and len(r.saddles) == 1
    assert sum(r.statuses.values()) == 128
    assert sum(p.hits for p in r.points) == r.statuses["converged"]
