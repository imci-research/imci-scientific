import itertools
import numpy as np
import pytest
from imci.assign import solve_sparse
from imci.assign._native import transport

def instance(seed):
    rng = np.random.default_rng(seed)
    n, k = 6, 3
    old = np.repeat(np.arange(k), 2)
    d = rng.integers(-20, 40, (n,k))
    a = rng.integers(0, 7, n)
    ptr = np.arange(0,n*k+1,k)
    dst = np.tile(np.arange(k),n)
    return d,a,old,ptr,dst

@pytest.mark.parametrize("seed", range(20))
def test_transport_exact(seed):
    d,a,old,ptr,dst = instance(seed)
    z,_,_ = transport(ptr.tolist(),dst.tolist(),d.ravel().tolist(),old.tolist(),3,10000000)
    feasible = [p for p in set(itertools.permutations(old))]
    opt = min(d[np.arange(len(old)),p].sum() for p in feasible)
    assert np.array_equal(np.bincount(z,minlength=3), [2,2,2])
    assert d[np.arange(len(old)),z].sum() == opt

@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("budget", [0,5,20])
def test_budget(seed,budget):
    d,a,old,ptr,dst = instance(seed)
    r = solve_sparse(ptr,dst,d.ravel(),old,a,[2,2,2],budget)
    feasible = [p for p in set(itertools.permutations(old)) if a[np.asarray(p)!=old].sum() <= budget]
    opt = min(d[np.arange(len(old)),p].sum() for p in feasible)
    assert np.array_equal(np.bincount(r.labels,minlength=3), [2,2,2])
    assert r.migration == a[r.labels!=old].sum() <= budget
    assert r.objective == d[np.arange(len(old)),r.labels].sum()
    assert r.lower_bound <= opt + 1e-7 <= r.objective + 1e-7

def test_work_limit():
    d,a,old,ptr,dst = instance(1)
    r = solve_sparse(ptr,dst,d.ravel(),old,a,[2,2,2],5,work_limit=1)
    assert r.status == "work_limit"
    assert np.array_equal(r.labels,old)

def test_invalid():
    with pytest.raises(ValueError):
        solve_sparse([0,2],[0,0],[1.,2.],[0],[1],[1],1)
    with pytest.raises(ValueError):
        solve_sparse([0,1],[1],[1.],[0],[1],[1,0],1)

def test_sparse_zero_capacity():
    r = solve_sparse([0,1,2],[0,1],[-1.,2.],[0,1],[1,1],[1,1,0],0)
    assert r.objective == r.lower_bound == 1
