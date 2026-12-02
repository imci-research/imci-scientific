from decimal import Decimal, localcontext

import numpy as np
import pytest
from imci.cluster import QuantumClustering, QuantumPotential


def reference(c, x, sigma):
    t = (x[:, None, :] - c[None, :, :]) / sigma
    u = 0.5 * np.einsum("qnd,qnd->qn", t, t)
    w = np.exp(u.min(axis=1, keepdims=True) - u)
    w /= w.sum(axis=1, keepdims=True)
    v = np.einsum("qn,qn->q", w, u)
    mt = np.einsum("qn,qnd->qd", w, t)
    cov = np.einsum("qn,qn,qnd->qd", w, u - v[:, None], t)
    return v, (mt - cov) / sigma


@pytest.mark.parametrize("dim", [1, 2, 16, 64, 128])
@pytest.mark.parametrize("sigma", [0.25, 1.0, 4.0])
def test_reference(dim, sigma):
    rng = np.random.default_rng(42)
    c, x = rng.normal(size=(37, dim)), rng.normal(size=(19, dim))
    p = QuantumPotential(c, sigma, workers=1)
    v, g = p.evaluate(x)
    rv, rg = reference(c, x, sigma)
    np.testing.assert_allclose(v, rv, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(g, rg, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(v, p.potential(x))


@pytest.mark.parametrize("y", [0.0, 1e4, 1e8])
@pytest.mark.parametrize("x", [-0.75, 0.0, 0.6])
def test_decimal_far_field(x, y):
    with localcontext() as ctx:
        ctx.prec = 80
        t = [(Decimal(x) - Decimal(c), Decimal(y)) for c in (-1, 1)]
        u = [sum(z*z for z in v)/2 for v in t]
        w = [(-(z-min(u))).exp() for z in u]
        w = [z/sum(w) for z in w]
        v = sum(a*b for a,b in zip(w,u))
        g = [sum(wi*(1+v-ui)*ti[j] for wi,ui,ti in zip(w,u,t)) for j in (0,1)]
    actual_v, actual_g = QuantumPotential([[-1.,0.],[1.,0.]],1.).evaluate([[x,y]])
    np.testing.assert_allclose(actual_v, [float(v)], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(actual_g, [[float(z) for z in g]], rtol=1e-13, atol=1e-13)


def test_duplicates_predict_and_copy():
    c = np.array([[1.,2.],[1.,2.]])
    model = QuantumClustering(1., workers=1).fit(c)
    c[:] = 99.
    np.testing.assert_array_equal(model.labels_, [0,0])
    np.testing.assert_array_equal(model.cluster_centers_, [[1.,2.]])
    np.testing.assert_array_equal(model.predict([[2.,3.],[0.,0.]]), [0,0])
    assert np.all(model.convergence_ == "assigned")


def test_two_clusters_and_saddle_prediction():
    qc = QuantumClustering(0.5).fit([[-2.],[-2.],[2.],[2.]])
    assert len(qc.cluster_centers_) == 2
    np.testing.assert_array_equal(qc.labels_, [0,0,1,1])
    r = qc.predict([[0.]], return_diagnostics=True)
    assert r.labels[0] == -1 and r.statuses[0] == "nonminimum"


def test_stationary_nonminimum_training():
    # Center at the symmetry point can be a maximum for this center family.
    c = np.array([[-1.],[-1.],[-1.],[0.],[1.],[1.],[1.]])
    qc = QuantumClustering(0.8, workers=1).fit(c)
    v,g = qc._potential.evaluate([[0.]])
    assert abs(g[0,0]) < 1e-12
    h = (qc.gradient([[1e-4]])-qc.gradient([[-1e-4]]))[0,0]/2e-4
    assert h < 0
    assert qc.labels_[3] == -1
    assert qc.convergence_[3] == "nonminimum"


def test_parallel_parity():
    rng = np.random.default_rng(2026)
    c = np.concatenate([rng.normal(-2, .15, (80, 2)), rng.normal(2, .15, (80, 2))])
    a = QuantumClustering(0.5, workers=1).fit(c).result_
    b = QuantumClustering(0.5, workers=4).fit(c).result_
    for key in ("labels", "centers", "endpoints", "statuses", "residuals", "iterations", "evaluations"):
        np.testing.assert_array_equal(getattr(a,key), getattr(b,key))


def test_empty_and_strided():
    c = np.arange(60.).reshape(10,6)[:, ::2]
    p = QuantumPotential(c, 1.)
    np.testing.assert_array_equal(p.potential(c), QuantumPotential(c.copy(), 1.).potential(c.copy()))
    assert p.evaluate(np.empty((0,3)))[1].shape == (0,3)
    assert QuantumClustering(1.).fit([[0.]]).predict(np.empty((0,1))).shape == (0,)


@pytest.mark.parametrize("c,sigma", [(np.empty((0,2)),1.),([[np.nan]],1.),([[0.]],0.),([[0.]],np.inf),([0.,1.],1.)])
def test_invalid(c,sigma):
    with pytest.raises(ValueError):
        QuantumPotential(c,sigma)


def test_unfitted_and_config():
    q = QuantumClustering(1.)
    with pytest.raises(ValueError): q.predict([[0.]])
    with pytest.raises(ValueError): QuantumClustering(1.,max_iter=0).fit([[0.]])
    q.fit([[0.]])
    q.set_params(sigma=2.)
    with pytest.raises(ValueError): q.predict([[0.]])
