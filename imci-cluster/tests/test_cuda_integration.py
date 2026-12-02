import sys

import numpy as np
import pytest
from imci.cluster import QuantumClustering, QuantumPotential
from imci.cluster import _cuda


def reference(c, q, sigma):
    t = (q[:, None, :] - c[None, :, :]) / sigma
    u = 0.5 * (t * t).sum(axis=2)
    w = np.exp(u.min(axis=1, keepdims=True) - u)
    w /= w.sum(axis=1, keepdims=True)
    v = (w * u).sum(axis=1)
    g = np.einsum('qn,qnd->qd', w * (1 + v[:, None] - u), t)
    return v, g


@pytest.mark.parametrize('d', [1, 2, 4, 8, 16, 32, 64, 128])
@pytest.mark.parametrize('sigma', [0.4, 2.0])
def test_matrix_arithmetic(d, sigma):
    rng = np.random.default_rng(42)
    c = rng.normal(size=(79, d))
    q = rng.normal(size=(11, d))
    p = _cuda.MatrixGaussian(np, c, sigma, 3)
    v, g = p.evaluate(q)
    rv, rg = reference(c, q, sigma)
    np.testing.assert_allclose(v, rv, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(g, rg, rtol=2e-10, atol=2e-10)
    assert p.evaluate(q[:0])[1].shape == (0, d)


@pytest.mark.parametrize('d', [1, 2, 8, 16, 64])
def test_matrix_descent_on_numpy(d):
    rng = np.random.default_rng(42)
    x = np.concatenate([rng.normal(-2, .15, (32, d)), rng.normal(2, .15, (32, d))])
    sigma = .5 * np.sqrt(d)
    p = _cuda.MatrixGaussian(np, x, sigma, 13)
    result = p.descend(x, 1e-6, 500)
    assert np.all(result.statuses == 'stationary')
    _, g = reference(x, result.endpoints, sigma)
    assert np.max(np.linalg.norm(g, axis=1)) <= 1.00001e-6
    assert np.all(result.iterations <= 500)
    assert np.all(result.evaluations >= 1)


def test_matrix_translation_and_limits():
    c = np.array([[-2., 0.], [2., 0.]]) + 1e8
    p = _cuda.MatrixGaussian(np, c, 1., 2)
    q = c + [[.25, .75], [-.3, .7]]
    v, g = p.evaluate(q)
    rv, rg = reference(c, q, 1.)
    np.testing.assert_allclose(v, rv, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g, rg, rtol=1e-12, atol=1e-12)
    r = p.descend(q, 1e-14, 1)
    assert np.all(r.iterations <= 1)
    assert set(r.statuses) <= {'stationary', 'stalled', 'max_iter'}


def test_policy_no_gpu_probe_without_profile_or_cpu(monkeypatch, tmp_path):
    monkeypatch.setenv('IMCI_CLUSTER_CALIBRATION_DIR', str(tmp_path / 'missing'))
    def fail(required):
        pytest.fail('CUDA availability should not be queried')
    monkeypatch.setattr(_cuda, 'cuda_module', fail)
    assert _cuda.choose_backend('cpu', 'auto', 100000, 64) == ('rust', None)
    with pytest.warns(RuntimeWarning, match='calibration'):
        assert _cuda.choose_backend('auto', 'auto', 1000, 64) == ('rust', None)
    with pytest.warns(RuntimeWarning, match='calibration'):
        assert _cuda.choose_backend('auto', 'auto', 10000, 8) == ('rust', None)


def test_policy_gpu_and_fallback(monkeypatch, tmp_path):
    from imci.cluster import _calibration as cal
    monkeypatch.setenv('IMCI_CLUSTER_CALIBRATION_DIR', str(tmp_path))
    cp = object()
    monkeypatch.setattr(_cuda, 'cuda_module', lambda required: cp)
    monkeypatch.setattr(_cuda, 'effective_batch', lambda cp, batch, n, d, b: min(batch,n))
    def timings(r, f, m):
        return {'rust': {'seconds': r, 'batch': None},
                'fused': {'seconds': f, 'batch': 2048},
                'matrix': {'seconds': m, 'batch': 2048}}
    rows = [{'n':2048,'d':2,'timings':timings(1.,.2,.5)},
            {'n':2048,'d':16,'timings':timings(1.,.5,.2)}]
    monkeypatch.setattr(cal,'load_profile', lambda *args: rows)
    assert _cuda.choose_backend('auto', 'auto', 2048, 2) == ('fused', cp)
    assert _cuda.choose_backend('auto', 'auto', 2048, 16) == ('matrix', cp)
    assert _cuda.choose_backend('cuda', 'matrix', 150, 2) == ('matrix', cp)
    monkeypatch.setattr(_cuda, 'cuda_module', lambda required: None)
    with pytest.warns(RuntimeWarning, match='calibration'):
        assert _cuda.choose_backend('auto', 'auto', 2048, 16) == ('rust', None)


@pytest.mark.parametrize('kwargs', [{'device':'gpu'}, {'backend':'invalid'},
    {'device':'cpu','backend':'fused'}, {'device':'auto','backend':'matrix'}, {'batch_size':0}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        QuantumClustering(1., **kwargs).fit([[0.]])


def test_cpu_api_and_reset(monkeypatch):
    monkeypatch.setitem(sys.modules, 'cupy', None)
    q = QuantumClustering(1., device='auto').fit([[0.],[0.]])
    assert q.backend_ == 'rust' and q.device_ == 'cpu' and q.batch_size_ is None
    assert q.get_params()['device'] == 'auto'
    q.set_params(device='cpu', batch_size=4)
    assert not hasattr(q, 'backend_')
    np.testing.assert_array_equal(q.fit_predict([[0.],[0.]]), [0,0])
    with pytest.raises(RuntimeError, match='CUDA requires'):
        QuantumClustering(1., device='cuda').fit([[0.]])


@pytest.fixture(scope='module')
def cp():
    if _cuda.cuda_module(required=False) is None:
        pytest.skip('CUDA device unavailable')
    return _cuda.cuda_module(required=True)


@pytest.mark.parametrize('backend', ['fused', 'matrix'])
@pytest.mark.parametrize('d', [1, 2, 8, 16, 64])
def test_gpu_fit_and_predict(cp, backend, d):
    rng = np.random.default_rng(81)
    x = np.concatenate([rng.normal(-2,.15,(50,d)), rng.normal(2,.15,(50,d))])
    sigma = .5*np.sqrt(d)
    cpu = QuantumClustering(sigma,workers=1).fit(x)
    gpu = QuantumClustering(sigma,workers=1,device='cuda',backend=backend,batch_size=19).fit(x)
    assert gpu.device_ == 'cuda' and gpu.backend_ == backend
    assert 1 <= gpu.batch_size_ <= 19
    np.testing.assert_array_equal(gpu.labels_, cpu.labels_)
    np.testing.assert_array_equal(gpu.predict(x), cpu.predict(x))
    assert np.all(gpu.convergence_ == 'assigned')
    # Every endpoint independently checked with the native stable evaluator.
    r = np.linalg.norm(cpu.gradient(gpu.result_.endpoints)*sigma, axis=1)
    assert r.max() <= 1.00001e-6
    np.testing.assert_array_equal(gpu.predict(x[:0]), np.empty(0,dtype=int))
    np.testing.assert_allclose(gpu.gradient(x[:3]),cpu.gradient(x[:3]))


@pytest.mark.parametrize('backend', ['fused','matrix'])
def test_gpu_nonminimum(cp, backend):
    x = np.array([[-1.],[-1.],[-1.],[0.],[1.],[1.],[1.]])
    q = QuantumClustering(.8,workers=1,device='cuda',backend=backend,batch_size=3).fit(x)
    assert q.labels_[3] == -1 and q.convergence_[3] == 'nonminimum'


@pytest.mark.parametrize('backend', ['fused','matrix'])
@pytest.mark.parametrize('d', [2,16,64])
def test_gpu_evaluator(cp,backend,d):
    rng=np.random.default_rng(81)
    x=rng.normal(size=(79,d)); q=rng.normal(size=(11,d)); sigma=.4
    p=(_cuda.FusedGaussian if backend=='fused' else _cuda.MatrixGaussian)(cp,x,sigma,3)
    v,g=p.evaluate(q)
    v0,g0=QuantumPotential(x,sigma,workers=1).evaluate(q)
    np.testing.assert_allclose(v,v0,rtol=2e-11,atol=2e-11)
    np.testing.assert_allclose(g,g0*sigma,rtol=2e-10,atol=2e-10)


def test_memory_budget():
    from types import SimpleNamespace
    pool = SimpleNamespace(free_bytes=lambda: 0)
    cp = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(memGetInfo=lambda: (3*2**20, 3*2**20))),
                         get_default_memory_pool=lambda: pool)
    f = _cuda.effective_batch(cp, 4096, 1000, 2, 'fused')
    m = _cuda.effective_batch(cp, 4096, 1000, 2, 'matrix')
    assert 1 <= m < f < 1000
    assert _cuda.effective_batch(cp, 2, 1000, 2, 'matrix') == 2
    with pytest.raises(MemoryError):
        _cuda.effective_batch(cp, 4096, 10**8, 2, 'matrix')
