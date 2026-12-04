import itertools

import numpy as np
import pytest

from imci.assign import build_candidates, solve_vectors


@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("seed", range(5))
def test_candidates(width, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(11, 6))[:, ::2]
    c = rng.normal(size=(4, 6))[:, ::2]
    old = np.arange(len(x)) % len(c)
    graph = build_candidates(x, c, old, candidate_count=width)
    distances = ((x[:, None, :] - c[None, :, :])**2).sum(axis=2)
    for i in range(len(x)):
        expected = sorted(set(np.argsort(distances[i], kind="stable")[:width]) | {old[i]})
        sl = slice(graph.indptr[i], graph.indptr[i+1])
        assert np.array_equal(graph.indices[sl], expected)
        np.testing.assert_allclose(graph.costs[sl], distances[i, expected])
    assert graph.edges <= len(x)*min(len(c), width+1)


def test_ties():
    graph = build_candidates([[0.]], [[1.], [-1.], [1.]], [2], candidate_count=1)
    assert graph.indices.tolist() == [0, 2]


@pytest.mark.parametrize("seed", range(12))
def test_full_domain_bounds(seed):
    rng = np.random.default_rng(seed)
    n, k = 6, 3
    x = rng.normal(size=(n, 4))
    c = rng.normal(size=(k, 4))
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
                      candidate_count=1, max_rounds=3)
    assert r.lower_bound <= optimum + 1e-7 <= r.objective + 1e-7
    assert np.array_equal(np.bincount(r.labels, minlength=k), [2, 2, 2])
    assert r.migration == a[r.labels != old].sum() <= budget
    assert np.isclose(r.objective, d[np.arange(n), r.labels].sum())
    if r.status == "gap_target":
        assert r.normalized_gap <= 0.005


def test_full_graph():
    r = solve_vectors([[0.], [10.]], [[10.], [0.]], [0, 1],
                      [1, 1], [1, 1], 2, candidate_count=2)
    assert r.objective == 0
    assert r.lower_bound == 0
    assert r.normalized_gap == 0


def test_invalid_vectors():
    with pytest.raises(ValueError):
        build_candidates([[float("nan")]], [[0.]], [0], candidate_count=1)
    with pytest.raises(ValueError):
        build_candidates([[1., 2.]], [[0.]], [0], candidate_count=1)
    with pytest.raises(ValueError):
        build_candidates([[1.]], [[0.]], [0], candidate_count=2)


def test_vector_work_limit():
    r = solve_vectors([[0.], [10.]], [[10.], [0.]], [0, 1],
                      [1, 1], [1, 1], 2, candidate_count=1, work_limit=1)
    assert r.work == 1
    assert r.status == "work_limit"
    assert np.array_equal(r.labels, [0, 1])


@pytest.mark.parametrize("workers", [0, 2, 4, 16])
def test_parallel_candidates(workers):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(37, 8))
    c = rng.normal(size=(7, 8))
    old = np.arange(len(x)) % len(c)
    serial = build_candidates(x, c, old, candidate_count=3)
    parallel = build_candidates(x, c, old, candidate_count=3, workers=workers)
    for name in ("indptr", "indices", "costs"):
        np.testing.assert_array_equal(getattr(serial, name), getattr(parallel, name))


@pytest.mark.parametrize("workers", [2, 4])
def test_parallel_pricing(workers):
    from imci.assign._native import VectorCosts

    rng = np.random.default_rng(5)
    x = rng.normal(size=(31, 4))
    c = rng.normal(size=(5, 4))
    old = np.arange(len(x)) % len(c)
    weights = rng.integers(0, 6, len(x))
    potential = rng.normal(size=len(c))
    model = VectorCosts(x, c, old.tolist(), weights.astype(float).tolist())
    serial = model.scan(2, potential.tolist(), 0.75, 1)
    parallel = model.scan(2, potential.tolist(), 0.75, workers)
    assert serial == parallel
    score = ((x[:, None] - c[None, :])**2).sum(axis=2)
    score += 0.75 * weights[:, None] * (old[:, None] != np.arange(len(c)))
    score -= potential
    assert np.isclose(serial[3], score.min(axis=1).sum())


def test_parallel_assignment():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(24, 4))
    c = rng.normal(size=(4, 4))
    old = np.arange(len(x)) % len(c)
    args = (x, c, old, np.ones(len(x), dtype=int), [6]*4, 8)
    serial = solve_vectors(*args, candidate_count=2, workers=1)
    parallel = solve_vectors(*args, candidate_count=2, workers=4)
    np.testing.assert_array_equal(serial.labels, parallel.labels)
    assert serial.objective == parallel.objective
    assert serial.lower_bound == parallel.lower_bound
    assert serial.work == parallel.work


@pytest.mark.parametrize("workers", [-1, 257])
def test_invalid_workers(workers):
    with pytest.raises(ValueError, match="workers"):
        build_candidates([[0.]], [[0.]], [0], candidate_count=1, workers=workers)


@pytest.mark.parametrize("seed", range(20))
def test_native_csr_union(seed):
    from imci.assign._vectors import CandidateGraph, _union

    rng = np.random.default_rng(seed)
    n, k = 31, 23
    def graph():
        ptr = [0]
        dst, costs = [], []
        for _ in range(n):
            row = np.sort(rng.choice(k, rng.integers(1, k+1), replace=False))
            dst.extend(row)
            costs.extend(rng.normal(size=len(row)))
            ptr.append(len(dst))
        return CandidateGraph(np.array(ptr, dtype=np.int64),
                              np.array(dst, dtype=np.int64), np.array(costs))
    a, b = graph(), graph()
    c = _union(a, b)
    for i in range(n):
        sa = slice(a.indptr[i], a.indptr[i+1])
        sb = slice(b.indptr[i], b.indptr[i+1])
        sc = slice(c.indptr[i], c.indptr[i+1])
        expected = dict(zip(b.indices[sb], b.costs[sb]))
        expected.update(zip(a.indices[sa], a.costs[sa]))
        np.testing.assert_array_equal(c.indices[sc], sorted(expected))
        np.testing.assert_array_equal(c.costs[sc], [expected[j] for j in sorted(expected)])
    assert not c.indptr.flags.writeable
    assert not c.indices.flags.writeable
    assert not c.costs.flags.writeable


def test_native_csr_invalid():
    from imci.assign._native import merge_csr

    ptr = np.array([0, 2], dtype=np.int64)
    dst = np.array([1, 0], dtype=np.int64)
    costs = np.ones(2)
    with pytest.raises(ValueError, match="sorted"):
        merge_csr(ptr, dst, costs, ptr, dst, costs)


@pytest.mark.parametrize("workers", [1, 4])
def test_native_scan_arrays(workers):
    from imci.assign._native import VectorCosts

    rng = np.random.default_rng(42)
    model = VectorCosts(rng.normal(size=(19, 7)), rng.normal(size=(9, 7)),
                        list(range(9))*2+[0], [1.0]*19)
    p = rng.normal(size=9).tolist()
    a = model.scan(3, p, 0.75, workers)
    b = model.scan_arrays(3, p, 0.75, workers)
    for x, y in zip(a[:3], b[:3]):
        np.testing.assert_array_equal(x, y)
    assert a[3] == b[3]


def test_vector_transport_tolerance():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 4))
    c = rng.normal(size=(4, 4))
    old = np.arange(len(x)) % len(c)
    a = np.ones(len(x), dtype=np.int64)
    r = solve_vectors(x, c, old, a, [6]*4, 8, candidate_count=2,
                      transport_tolerance=0.01, recover_cycles=True)
    assert r.migration == a[r.labels != old].sum() <= 8
    assert np.array_equal(np.bincount(r.labels, minlength=4), [6]*4)
    assert r.lower_bound <= r.objective+1e-7


def test_vector_secant():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 4))
    c = rng.normal(size=(4, 4))
    old = np.arange(len(x)) % len(c)
    a = np.ones(len(x), dtype=np.int64)
    r = solve_vectors(x, c, old, a, [6]*4, 8, candidate_count=2,
                      multiplier_search="secant", recover_cycles=True)
    assert r.migration == a[r.labels != old].sum() <= 8
    assert np.array_equal(np.bincount(r.labels, minlength=4), [6]*4)
    assert r.lower_bound <= r.objective+1e-7


@pytest.mark.parametrize("seed", range(12))
def test_warm_vector_rounds(seed):
    rng = np.random.default_rng(seed)
    n, k = 6, 3
    x = rng.normal(size=(n, 4))
    c = rng.normal(size=(k, 4))
    old = np.repeat(np.arange(k), 2)
    a = rng.integers(0, 5, n)
    budget = 5
    d = ((x[:, None]-c[None, :])**2).sum(axis=2)
    feasible = [z for z in set(itertools.permutations(old))
                if a[np.asarray(z) != old].sum() <= budget]
    optimum = min(d[np.arange(n), z].sum() for z in feasible)
    r = solve_vectors(x, c, old, a, [2]*k, budget,
                      candidate_count=1, max_rounds=4, warm_rounds=True,
                      multiplier_search="secant", recover_cycles=True)
    assert r.lower_bound <= optimum+1e-7 <= r.objective+1e-7
    assert np.array_equal(np.bincount(r.labels, minlength=k), [2]*k)
    assert r.migration == a[r.labels != old].sum() <= budget
    assert np.isclose(r.initial_objective, d[np.arange(n), old].sum())
    assert np.isclose(r.objective, d[np.arange(n), r.labels].sum())


@pytest.mark.parametrize("seed", range(12))
def test_vector_dual_warm_rounds(seed):
    rng = np.random.default_rng(seed)
    n, k = 6, 3
    x = rng.normal(size=(n, 4))
    c = rng.normal(size=(k, 4))
    old = np.repeat(np.arange(k), 2)
    a = rng.integers(1, 5, n)
    budget = 5
    d = ((x[:, None]-c[None, :])**2).sum(axis=2)
    feasible = [z for z in set(itertools.permutations(old))
                if a[np.asarray(z) != old].sum() <= budget]
    optimum = min(d[np.arange(n), z].sum() for z in feasible)
    r = solve_vectors(x, c, old, a, [2]*k, budget,
                      candidate_count=1, max_rounds=4, warm_rounds=True,
                      warm_duals=True, multiplier_search="secant",
                      transport_tolerance=0.01, recover_cycles=True)
    assert r.lower_bound <= optimum+1e-7 <= r.objective+1e-7
    assert np.array_equal(np.bincount(r.labels, minlength=k), [2]*k)
    assert r.migration == a[r.labels != old].sum() <= budget
    assert np.isclose(r.objective, d[np.arange(n), r.labels].sum())


@pytest.mark.parametrize("seed", range(12))
def test_staged_round_bounds(seed):
    rng = np.random.default_rng(seed)
    n, k = 6, 3
    x = rng.normal(size=(n, 4))
    c = rng.normal(size=(k, 4))
    old = np.repeat(np.arange(k), 2)
    a = rng.integers(1, 5, n)
    budget = 5
    distances = ((x[:, None]-c[None, :])**2).sum(axis=2)
    feasible = [z for z in set(itertools.permutations(old))
                if a[np.asarray(z) != old].sum() <= budget]
    optimum = min(distances[np.arange(n), z].sum() for z in feasible)
    r = solve_vectors(x, c, old, a, [2]*k, budget,
                      candidate_count=1, max_rounds=4, work_limit=100000,
                      staged_rounds=True, warm_rounds=True, warm_duals=True,
                      multiplier_search="secant", recover_cycles=True)
    assert r.lower_bound <= optimum+1e-7 <= r.objective+1e-7
    assert np.array_equal(np.bincount(r.labels, minlength=k), [2]*k)
    assert r.migration == a[r.labels != old].sum() <= budget
    assert r.work == sum(h.work for h in r.round_history) <= 100000
    assert r.flow_solves == sum(h.flow_solves for h in r.round_history)
    assert r.rounds == len(r.round_history)
    assert r.round_history[0].work_allowance == 25000
    assert all(0 <= h.work <= h.work_allowance for h in r.round_history)
    assert all(h.full_lower_bound <= optimum+1e-7 for h in r.round_history)
    assert r.round_history[-1].edges == r.graph.edges
    assert all(a.full_lower_bound <= b.full_lower_bound
               for a, b in zip(r.round_history, r.round_history[1:]))
    assert all(a.objective >= b.objective
               for a, b in zip(r.round_history, r.round_history[1:]))


def test_staged_round_small_allowance():
    r = solve_vectors([[0.], [10.]], [[10.], [0.]], [0, 1],
                      [1, 1], [1, 1], 2, candidate_count=1,
                      max_rounds=4, work_limit=1, staged_rounds=True)
    assert r.work == 1
    assert r.status == "work_limit"
    assert r.round_history[0].work_allowance == 1
    assert r.labels.tolist() == [0, 1]


def test_staged_round_reuses_remaining_work():
    r = solve_vectors([[0.], [10.]], [[10.], [0.]], [0, 1],
                      [1, 1], [1, 1], 1, candidate_count=2,
                      max_rounds=4, work_limit=400000, gap_target=None,
                      staged_rounds=True)
    assert r.rounds == 2
    assert r.round_history[0].work_allowance == 100000
    assert r.round_history[1].work_allowance == 400000-r.round_history[0].work
    assert r.work <= 400000
    assert r.migration <= 1
