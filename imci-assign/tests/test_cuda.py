import itertools
import os

import numpy as np
import pytest

from imci.assign import build_candidates, solve_vectors


def test_invalid_backend():
    with pytest.raises(ValueError, match="backend"):
        build_candidates([[0.]], [[0.]], [0], candidate_count=1, backend="invalid")


@pytest.fixture(scope="module")
def cuda():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("no CUDA devices")
        cp.zeros(1, dtype=cp.float64).get()
    except Exception as exc:
        if os.environ.get("IMCI_REQUIRE_CUDA") == "1":
            pytest.fail(f"CUDA unavailable: {exc}")
        pytest.skip(f"CUDA unavailable: {exc}")
    return cp


@pytest.mark.parametrize("dim", [1, 17, 32, 65, 128])
@pytest.mark.parametrize("width", [1, 3, 7])
def test_cuda_candidates(cuda, dim, width):
    rng = np.random.default_rng(dim)
    x = rng.normal(size=(19, dim))
    c = rng.normal(size=(7, dim))
    old = np.arange(len(x)) % len(c)
    cpu = build_candidates(x, c, old, candidate_count=width)
    gpu = build_candidates(x, c, old, candidate_count=width,
                           backend="cuda", tile_pairs=21)
    np.testing.assert_array_equal(cpu.indptr, gpu.indptr)
    np.testing.assert_array_equal(cpu.indices, gpu.indices)
    np.testing.assert_allclose(cpu.costs, gpu.costs, rtol=2e-14, atol=1e-14)


def test_cuda_ties(cuda):
    r = build_candidates([[0.]], [[1.], [-1.], [1.]], [2],
                         candidate_count=1, backend="cuda", tile_pairs=3)
    assert r.indices.tolist() == [0, 2]


def test_cuda_reduced_costs(cuda):
    from imci.assign._cuda import CudaVectorCosts
    from imci.assign._native import VectorCosts

    rng = np.random.default_rng(42)
    x = rng.normal(size=(23, 67))
    c = rng.normal(size=(8, 67))
    old = np.arange(len(x)) % len(c)
    a = rng.integers(0, 9, len(x))
    p = rng.normal(size=len(c))
    cpu = VectorCosts(x, c, old.tolist(), a.astype(float).tolist())
    gpu = CudaVectorCosts(x, c, old, a, 0, 40)
    expected = cpu.scan(3, p.tolist(), 0.75)
    actual = gpu.scan(3, p.tolist(), 0.75)
    np.testing.assert_array_equal(expected[0], actual[0])
    np.testing.assert_array_equal(expected[1], actual[1])
    np.testing.assert_allclose(expected[2], actual[2], rtol=2e-14)
    assert np.isclose(expected[3], actual[3], rtol=2e-14)


@pytest.mark.parametrize("seed", range(6))
def test_cuda_assignment(cuda, seed):
    rng = np.random.default_rng(seed)
    n, k = 6, 3
    x = rng.normal(size=(n, 9))
    c = rng.normal(size=(k, 9))
    old = np.repeat(np.arange(k), 2)
    a = rng.integers(0, 5, n)
    budget = 5
    d = ((x[:, None] - c[None, :])**2).sum(axis=2)
    feasible = [
        z for z in set(itertools.permutations(old))
        if a[np.asarray(z) != old].sum() <= budget
    ]
    optimum = min(d[np.arange(n), z].sum() for z in feasible)
    r = solve_vectors(x, c, old, a, [2, 2, 2], budget,
                      candidate_count=1, backend="cuda", tile_pairs=6)
    assert r.lower_bound <= optimum + 1e-7 <= r.objective + 1e-7
    assert np.array_equal(np.bincount(r.labels, minlength=k), [2, 2, 2])
    assert r.migration == a[r.labels != old].sum() <= budget
    assert np.isclose(r.objective, d[np.arange(n), r.labels].sum())


def test_cuda_overflow(cuda):
    with pytest.raises(ValueError, match="overflow"):
        build_candidates([[1e200]], [[-1e200]], [0], candidate_count=1,
                         backend="cuda", tile_pairs=1)
