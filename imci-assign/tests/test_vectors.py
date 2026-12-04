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
