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


@pytest.mark.parametrize("dim", [1, 17, 32, 65, 128, 513])
@pytest.mark.parametrize("offset", [0.0, 1e7])
def test_mixed_candidates(cuda, dim, offset):
    rng = np.random.default_rng(dim)
    x = rng.normal(size=(13, dim))+offset
    c = rng.normal(size=(53, dim))+offset
    old = np.arange(len(x)) % len(c)
    args = (x, c, old)
    fp64 = build_candidates(*args, candidate_count=3, backend="cuda", tile_pairs=159)
    mixed = build_candidates(*args, candidate_count=3, backend="cuda_mixed", tile_pairs=159)
    np.testing.assert_array_equal(fp64.indptr, mixed.indptr)
    np.testing.assert_array_equal(fp64.indices, mixed.indices)
    np.testing.assert_array_equal(fp64.costs, mixed.costs)


@pytest.mark.parametrize("scale", [1e-25, 1.0, 1e12, 1e18])
def test_mixed_reduced_costs(cuda, scale):
    from imci.assign._cuda import CudaVectorCosts

    rng = np.random.default_rng(42)
    x = rng.normal(size=(19, 67))*scale
    c = rng.normal(size=(79, 67))*scale
    old = np.arange(len(x)) % len(c)
    a = rng.integers(0, 9, len(x))
    p = rng.normal(size=len(c))*scale**2
    fp64 = CudaVectorCosts(x, c, old, a, 0, 237)
    mixed = CudaVectorCosts(x, c, old, a, 0, 237, precision="mixed")
    expected = fp64.scan(4, p, scale**2)
    actual = mixed.scan(4, p, scale**2)
    for left, right in zip(expected[:3], actual[:3]):
        np.testing.assert_array_equal(left, right)
    assert expected[3] == actual[3]


def test_mixed_cutoff_ties(cuda):
    c = np.arange(60, dtype=float)[:, None]
    c[:15] = 1.0
    args = ([[0.]], c, [59])
    fp64 = build_candidates(*args, candidate_count=2, backend="cuda")
    mixed = build_candidates(*args, candidate_count=2, backend="cuda_mixed")
    np.testing.assert_array_equal(fp64.indices, mixed.indices)
    np.testing.assert_array_equal(fp64.costs, mixed.costs)


def test_mixed_assignment(cuda):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(96, 17))
    c = rng.normal(size=(24, 17))
    old = np.arange(len(x)) % len(c)
    a = rng.integers(1, 6, len(x))
    args = (x, c, old, a, [4]*24, 64)
    fp64 = solve_vectors(*args, candidate_count=3, backend="cuda")
    mixed = solve_vectors(*args, candidate_count=3, backend="cuda_mixed")
    np.testing.assert_array_equal(fp64.labels, mixed.labels)
    assert fp64.objective == mixed.objective
    assert fp64.lower_bound == mixed.lower_bound
    assert mixed.migration == a[mixed.labels != old].sum() <= 64


def test_mixed_sparse_refinement_indices(cuda):
    # Sparse, nonconsecutive destinations and multiple rows ensure that
    # row and column coordinates cannot be interchanged in the raw kernel.
    from imci.assign._cuda import CudaVectorCosts

    c = np.arange(64, dtype=np.float64)[:, None] * 10
    x = np.array([[530.25], [70.5], [310.75], [190.125]])
    old = np.array([3, 60, 2, 48])
    weights = np.zeros(4)
    model = CudaVectorCosts(x, c, old, weights, 0, 128, precision="mixed")
    expected = build_candidates(x, c, old, candidate_count=2, backend="cpu")
    # Require the selective path rather than allowing a silent FP64 fallback.
    def unexpected_fallback(*args):
        pytest.fail("unexpected FP64 tile fallback")
    model._fp64_tile = unexpected_fallback
    ptr, dst, costs, lower = model.scan(2, np.zeros(64), 0.0)
    np.testing.assert_array_equal(ptr, expected.indptr)
    np.testing.assert_array_equal(dst, expected.indices)
    np.testing.assert_array_equal(costs, expected.costs)
    assert lower == float(((x-c[[53,7,31,19]])**2).sum())


@pytest.mark.parametrize("dim", [1, 17, 128, 513])
@pytest.mark.parametrize("width", [1, 8, 16])
def test_fused_candidates(cuda, dim, width):
    rng = np.random.default_rng(dim)
    x = rng.normal(size=(23, dim))
    c = rng.normal(size=(257, dim))
    old = np.arange(len(x)) % len(c)
    args = (x, c, old)
    fp64 = build_candidates(*args, candidate_count=width, backend="cuda", tile_pairs=771)
    fused = build_candidates(*args, candidate_count=width, backend="cuda_fused", tile_pairs=771)
    for field in ("indptr", "indices", "costs"):
        np.testing.assert_array_equal(getattr(fp64, field), getattr(fused, field))


def test_fused_no_fallback(cuda):
    from imci.assign._cuda import CudaVectorCosts

    c = np.arange(257, dtype=float)[:, None]*10
    x = np.array([[530.25], [70.5], [310.75], [190.125]])
    old = np.array([3, 60, 2, 48])
    a = np.array([0, 3, 1, 2])
    p = np.linspace(-1, 1, len(c))
    ref = CudaVectorCosts(x, c, old, a, 0, 514)
    fused = CudaVectorCosts(x, c, old, a, 0, 514, precision="fused")
    def unexpected_fallback(*args):
        pytest.fail("unexpected selection fallback")
    fused._mixed_tile = unexpected_fallback
    expected = ref.scan(3, p, 0.75)
    actual = fused.scan(3, p, 0.75)
    for left, right in zip(expected[:3], actual[:3]):
        np.testing.assert_array_equal(left, right)
    assert expected[3] == actual[3]


@pytest.mark.parametrize("k,width,offset", [(257, 3, 1e7), (257, 17, 0.0), (4097, 3, 0.0)])
def test_fused_fallback(cuda, k, width, offset):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 17))+offset
    c = rng.normal(size=(k, 17))+offset
    old = np.arange(4)
    ref = build_candidates(x, c, old, candidate_count=width, backend="cuda")
    fused = build_candidates(x, c, old, candidate_count=width, backend="cuda_fused")
    for field in ("indptr", "indices", "costs"):
        np.testing.assert_array_equal(getattr(ref, field), getattr(fused, field))


@pytest.mark.parametrize("ties", [12, 150])
def test_fused_ties(cuda, ties):
    c = np.arange(257, dtype=float)[:, None]
    c[:ties] = 0.0
    ref = build_candidates([[0.]], c, [256], candidate_count=3, backend="cuda")
    fused = build_candidates([[0.]], c, [256], candidate_count=3, backend="cuda_fused")
    for field in ("indptr", "indices", "costs"):
        np.testing.assert_array_equal(getattr(ref, field), getattr(fused, field))


def test_fused_assignment(cuda):
    rng = np.random.default_rng(33)
    x = rng.normal(size=(128, 17))
    c = rng.normal(size=(32, 17))
    old = np.arange(len(x)) % len(c)
    a = rng.integers(1, 6, len(x))
    args = (x, c, old, a, [4]*32, 96)
    ref = solve_vectors(*args, candidate_count=3, backend="cuda")
    fused = solve_vectors(*args, candidate_count=3, backend="cuda_fused")
    np.testing.assert_array_equal(ref.labels, fused.labels)
    assert ref.objective == fused.objective
    assert ref.lower_bound == fused.lower_bound
    assert fused.migration == a[fused.labels != old].sum() <= 96


@pytest.mark.parametrize("dim", [1, 17, 128, 513])
@pytest.mark.parametrize("width", [1, 8, 16])
def test_gemm_candidates(cuda, dim, width):
    rng = np.random.default_rng(dim)
    x = rng.normal(size=(23, dim))
    c = rng.normal(size=(257, dim))
    old = np.arange(len(x)) % len(c)
    ref = build_candidates(x, c, old, candidate_count=width, backend="cuda", tile_pairs=771)
    actual = build_candidates(x, c, old, candidate_count=width, backend="cuda_gemm", tile_pairs=771)
    for field in ("indptr", "indices", "costs"):
        np.testing.assert_array_equal(getattr(ref, field), getattr(actual, field))


def test_gemm_no_fallback(cuda):
    from imci.assign._cuda import CudaVectorCosts

    rng = np.random.default_rng(42)
    x = rng.normal(size=(19, 128))
    c = rng.normal(size=(257, 128))
    old = np.arange(len(x))
    a = rng.integers(1, 6, len(x))
    p = rng.normal(size=len(c))
    ref = CudaVectorCosts(x, c, old, a, 0, 771)
    actual = CudaVectorCosts(x, c, old, a, 0, 771, precision="gemm")
    def unexpected_fallback(*args):
        pytest.fail("unexpected GEMM selection fallback")
    actual._mixed_tile = unexpected_fallback
    assert actual.gemm is not None
    left = ref.scan(8, p, 0.75)
    right = actual.scan(8, p, 0.75)
    for expected, observed in zip(left[:3], right[:3]):
        np.testing.assert_array_equal(expected, observed)
    assert left[3] == right[3]
    assert actual.gemm_tiles == 7


@pytest.mark.parametrize("scale,offset", [(1.0, 10000.0), (1e-8, 0.0), (1e5, 0.0), (1.0, 0.0)])
def test_gemm_cancellation(cuda, scale, offset):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(5, 17))*scale+offset
    c = rng.normal(size=(257, 17))*scale+offset
    c[:5] = x
    c[5:10] = x + scale*1e-5
    old = np.arange(5)+250
    ref = build_candidates(x, c, old, candidate_count=3, backend="cuda")
    actual = build_candidates(x, c, old, candidate_count=3, backend="cuda_gemm")
    for field in ("indptr", "indices", "costs"):
        np.testing.assert_array_equal(getattr(ref, field), getattr(actual, field))


def test_gemm_screen_error(cuda):
    from imci.assign._gemm import GemmScreen

    rng = np.random.default_rng(19)
    for offset in (0.0, 10000.0):
        x = rng.normal(size=(9, 65))+offset
        c = rng.normal(size=(37, 65))+offset
        g = GemmScreen(cuda, cuda.asarray(x), cuda.asarray(c))
        raw, error = g.tile(0, len(x))
        exact = ((x[:, None, :]-c[None, :, :])**2).sum(axis=2)
        assert np.all(np.abs(cuda.asnumpy(raw)-exact) <= cuda.asnumpy(error)[:, None])


def test_gemm_assignment(cuda):
    rng = np.random.default_rng(33)
    x = rng.normal(size=(128, 17))
    c = rng.normal(size=(32, 17))
    old = np.arange(len(x)) % len(c)
    a = rng.integers(1, 6, len(x))
    args = (x, c, old, a, [4]*32, 96)
    ref = solve_vectors(*args, candidate_count=3, backend="cuda")
    actual = solve_vectors(*args, candidate_count=3, backend="cuda_gemm")
    np.testing.assert_array_equal(ref.labels, actual.labels)
    assert ref.objective == actual.objective
    assert ref.lower_bound == actual.lower_bound


@pytest.mark.parametrize("precision,ties", [("fused", False), ("gemm", False), ("fused", True)])
def test_cuda_profile(cuda, precision, ties):
    from collections import Counter
    from imci.assign._cuda import CudaVectorCosts

    class Profile:
        def __init__(self):
            self.counts = Counter()
            self.stages = Counter()

        def add(self, name, count):
            self.counts[name] += count

        def mark(self, stage, synchronize=True):
            self.stages[stage] += 1

    c = np.arange(257, dtype=np.float64)[:, None]*10
    x = np.array([[530.25], [70.5], [310.75], [190.125]])
    if ties:
        c[:] = 0.0
        x[:] = 0.0
    old = np.array([3, 60, 2, 48])
    weights = np.zeros(4)
    model = CudaVectorCosts(x, c, old, weights, 0, 514, precision=precision)
    ref = model.scan(2, np.zeros(257), 0.0)
    profile = Profile()
    model.profile = profile
    actual = model.scan(2, np.zeros(257), 0.0)
    for a, b in zip(ref[:3], actual[:3]):
        np.testing.assert_array_equal(a, b)
    assert ref[3] == actual[3]
    assert profile.counts["tiles"] == 2
    assert profile.counts["screened_pairs"] == 4*257
    assert profile.counts["fused_attempted_rows"] == 4
    assert profile.stages["csr_assembly"] == 2
    if precision == "gemm":
        assert profile.counts["gemm_tiles"] == 2
    if ties:
        assert profile.counts["fallback_rows"] == 4
        assert profile.counts["fused_failed_rows"] == 4
        assert profile.counts["fused_eligible_pairs"] == 4*257
        assert profile.counts["fused_refined_pairs"] == 0
        assert profile.counts["fp64_pairs"] == 4*257
    elif precision == "fused":
        assert profile.counts["fallback_rows"] == 0
        assert profile.counts["fused_refined_pairs"] >= 8
        assert profile.counts["fused_eligible_pairs"] == profile.counts["fused_refined_pairs"]
