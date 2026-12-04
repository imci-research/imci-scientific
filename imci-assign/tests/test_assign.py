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

@pytest.mark.parametrize("seed", range(12))
def test_persistent_transport(seed):
    from imci.assign._native import TransportGraph
    d,a,old,ptr,dst = instance(seed)
    graph = TransportGraph(ptr.tolist(), dst.tolist(), old.tolist(), 3)
    feasible = list(set(itertools.permutations(old)))
    rng = np.random.default_rng(seed)
    for step in range(6):
        cost = (d + rng.integers(-100,101,d.shape)).astype(np.int64)
        z,prices,work = graph.solve(cost.ravel().tolist(),10000000,step % 2 == 0)
        opt = min(cost[np.arange(len(old)),p].sum() for p in feasible)
        assert np.array_equal(np.bincount(z,minlength=3), [2,2,2])
        assert cost[np.arange(len(old)),z].sum() == opt
        price = np.asarray(prices)
        assert (cost-price).min(axis=1).sum()+2*price.sum() <= opt+1e-7

def test_persistent_recovery():
    from imci.assign._native import TransportGraph
    d,a,old,ptr,dst = instance(17)
    graph = TransportGraph(ptr.tolist(),dst.tolist(),old.tolist(),3)
    z,_,work = graph.solve(d.ravel().tolist(),7)
    assert z is None and work == 7
    z,_,_ = graph.solve(d.ravel().tolist(),10000000)
    feasible = list(set(itertools.permutations(old)))
    assert np.array_equal(np.bincount(z,minlength=3), [2,2,2])
    assert d[np.arange(len(old)),z].sum() == min(d[np.arange(len(old)),p].sum() for p in feasible)

def test_budget_work_accounting():
    d,a,old,ptr,dst = instance(3)
    r = solve_sparse(ptr,dst,d.ravel(),old,a,[2,2,2],5,work_limit=1)
    assert r.work == 1 and r.status == "work_limit"

@pytest.mark.parametrize("seed", range(10))
def test_sparse_budget_reference(seed):
    rng = np.random.default_rng(seed)
    n,k=9,3
    old=np.repeat(np.arange(k),3)
    d=rng.integers(-20,40,(n,k))
    a=rng.integers(0,7,n)
    mask=rng.random((n,k))<0.45
    mask[np.arange(n),old]=True
    ptr=np.r_[0,np.cumsum(mask.sum(axis=1))]
    dst=np.nonzero(mask)[1]
    feasible=[p for p in set(itertools.permutations(old)) if
              mask[np.arange(n),p].all() and a[np.asarray(p)!=old].sum()<=10]
    opt=min(d[np.arange(n),p].sum() for p in feasible)
    r=solve_sparse(ptr,dst,d[mask],old,a,[3,3,3],10)
    assert mask[np.arange(n),r.labels].all()
    assert np.array_equal(np.bincount(r.labels,minlength=k),[3,3,3])
    assert r.migration == a[r.labels!=old].sum() <= 10
    assert r.lower_bound <= opt + 1e-7 <= r.objective + 1e-7

@pytest.mark.parametrize("n", [16,64,256])
def test_long_cycle(n):
    old=np.arange(n,dtype=np.int64)
    dst=np.sort(np.stack([old,(old+1)%n],axis=1),axis=1)
    ptr=np.arange(0,2*n+1,2)
    costs=np.where(dst==old[:,None],10,0).astype(np.int64)
    z,_,_=transport(ptr.tolist(),dst.ravel().tolist(),costs.ravel().tolist(),
                    old.tolist(),n,10000000)
    assert np.array_equal(z,(old+1)%n)

def test_disconnected_residual_components():
    old=[0,1,2,3]
    ptr=[0,2,4,5,6]
    dst=[0,1,0,1,2,3]
    z,_,_=transport(ptr,dst,[10,0,0,10,7,9],old,4,1000000)
    assert z == [1,0,2,3]

def test_integer_cost_scaling():
    from imci.assign import _integer_costs
    q = np.array([4., 1., 8., 2.])
    rows = np.array([0, 0, 1, 1])
    old = np.array([0, 3])
    scaled, factor = _integer_costs(q, rows, old, 0.0)
    assert factor == 1
    assert np.array_equal(scaled, [0, -3, 6, 0])
    q[1] = 1.125
    scaled, factor = _integer_costs(q, rows, old, 0.125)
    assert factor == 8
    assert np.array_equal(scaled, [0, -23, 48, 0])


@pytest.mark.parametrize("seed", range(12))
def test_positive_cost_bracket(seed):
    d, a, old, ptr, dst = instance(seed)
    a = a + 1
    budget = int(a.sum() // 3)
    r = solve_sparse(ptr, dst, d.ravel(), old, a, [2, 2, 2], budget)
    feasible = [
        p for p in set(itertools.permutations(old))
        if a[np.asarray(p) != old].sum() <= budget
    ]
    opt = min(d[np.arange(len(old)), p].sum() for p in feasible)
    assert np.array_equal(np.bincount(r.labels, minlength=3), [2, 2, 2])
    assert r.migration == a[r.labels != old].sum() <= budget
    assert r.lower_bound <= opt + 1e-7 <= r.objective + 1e-7


def test_gap_target():
    ptr = [0, 2, 4]
    dst = [0, 1, 0, 1]
    d = [4., 0., 0., 4.]
    old = [0, 1]
    r = solve_sparse(ptr, dst, d, old, [1, 1], [1, 1], 2,
                     gap_target=0.0)
    assert r.status == "gap_target"
    assert r.objective == r.lower_bound == 0
    assert r.initial_objective == 8
    assert r.normalized_gap == 0


@pytest.mark.parametrize("target", [-1, 1, float("nan"), float("inf")])
def test_invalid_gap_target(target):
    with pytest.raises(ValueError, match="gap_target"):
        solve_sparse([0, 1], [0], [1.], [0], [1], [1], 0,
                     gap_target=target)


@pytest.mark.parametrize("seed", range(12))
def test_gap_target_reference(seed):
    d, a, old, ptr, dst = instance(seed)
    a = a + 1
    budget = int(a.sum() // 3)
    args = (ptr, dst, d.ravel(), old, a, [2, 2, 2], budget)
    full = solve_sparse(*args)
    r = solve_sparse(*args, gap_target=0.05)
    feasible = [
        z for z in set(itertools.permutations(old))
        if a[np.asarray(z) != old].sum() <= budget
    ]
    optimum = min(d[np.arange(len(old)), z].sum() for z in feasible)
    assert r.lower_bound <= optimum + 1e-7 <= r.objective + 1e-7
    assert r.work <= full.work
    assert r.flow_solves <= full.flow_solves
    assert r.migration == a[r.labels != old].sum() <= budget
    assert np.array_equal(np.bincount(r.labels, minlength=3), [2, 2, 2])
    if r.status == "gap_target":
        assert r.normalized_gap <= 0.05


def test_recover_disjoint_cycles():
    from imci.assign._native import recover_cycles

    incumbent = [0, 1, 2, 3]
    proposed = [1, 0, 3, 2]
    result = recover_cycles(
        incumbent, proposed, incumbent, [1]*4, [-10., -10., -3., -3.], 4, 2,
    )
    assert result == [1, 0, 2, 3]


def test_recovery_releases_budget():
    from imci.assign._native import recover_cycles

    incumbent = [1, 0, 2, 3]
    proposed = [0, 1, 3, 2]
    result = recover_cycles(
        incumbent, proposed, [0, 1, 2, 3], [1]*4, [-1., -1., -10., -10.], 4, 2,
    )
    assert result == proposed


@pytest.mark.parametrize("seed", range(20))
def test_recovery_random_cycles(seed):
    from imci.assign._native import recover_cycles

    rng = np.random.default_rng(seed)
    n, k = 150, 17
    old = np.arange(n) % k
    incumbent = rng.permutation(old)
    proposed = rng.permutation(old)
    weights = rng.integers(0, 10, n)
    delta = rng.normal(size=n)
    budget = int(weights[incumbent != old].sum())
    result = np.asarray(recover_cycles(
        incumbent.tolist(), proposed.tolist(), old.tolist(),
        weights.tolist(), delta.tolist(), k, budget,
    ))
    assert np.array_equal(np.bincount(result, minlength=k), np.bincount(old, minlength=k))
    assert np.all((result == incumbent) | (result == proposed))
    assert weights[result != old].sum() <= budget
    assert delta[result != incumbent].sum() <= 1e-12


def test_recovery_rejects_unbalanced():
    from imci.assign._native import recover_cycles

    with pytest.raises(ValueError, match="occupancies"):
        recover_cycles([0, 1], [1, 1], [0, 1], [1, 1], [-1., -1.], 2, 2)


def test_sparse_cycle_recovery():
    from imci.assign import solve_sparse

    ptr = [0, 2, 4, 6, 8]
    dst = [0, 1, 0, 1, 2, 3, 2, 3]
    costs = [10., 0., 0., 10., 10., 0., 0., 10.]
    args = (ptr, dst, costs, [0, 1, 2, 3], [1]*4, [1]*4, 2)
    result = solve_sparse(*args, recover_cycles=True, bisections=12)
    assert result.objective == 20.0
    assert result.migration == 2
    assert result.lower_bound <= result.objective + 1e-8
    assert np.array_equal(np.bincount(result.labels, minlength=4), [1]*4)


def test_transport_array_interface():
    from imci.assign._native import TransportGraph

    ptr = np.array([0, 2, 4], dtype=np.int64)
    dst = np.array([0, 1, 0, 1], dtype=np.int64)
    old = np.array([0, 1], dtype=np.int64)
    costs = np.array([4, 0, 0, 4], dtype=np.int64)
    a = TransportGraph(ptr.tolist(), dst.tolist(), old.tolist(), 2)
    b = TransportGraph.from_arrays(ptr, dst, old, 2)
    for cost in (costs, costs[::-1], costs):
        left = a.solve(cost.tolist(), 100000)
        right = b.solve_array(cost, 100000)
        np.testing.assert_array_equal(left[0], right[0])
        np.testing.assert_array_equal(left[1], right[1])
        assert left[2] == right[2]
    interrupted = b.solve_array(costs, 1)
    assert interrupted[0] is None
    assert interrupted[1].size == 0
    assert interrupted[2] == 1
    assert b.solve_array(costs, 100000)[0].tolist() == [1, 0]


def test_transport_array_negative_index():
    from imci.assign._native import TransportGraph

    with pytest.raises(ValueError, match="invalid index"):
        TransportGraph.from_arrays(
            np.array([0, 1], dtype=np.int64),
            np.array([-1], dtype=np.int64),
            np.array([0], dtype=np.int64), 1,
        )


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("tolerance", [0.5, 5.0])
def test_transport_approximate_bound(seed, tolerance):
    from imci.assign._native import TransportGraph

    rng = np.random.default_rng(seed)
    n, k = 20, 5
    old = np.arange(n, dtype=np.int64) % k
    ptr = np.arange(0, n*k+1, k, dtype=np.int64)
    dst = np.tile(np.arange(k, dtype=np.int64), n)
    cost = rng.integers(-100, 101, n*k, dtype=np.int64)
    cap = np.bincount(old, minlength=k)
    graph = TransportGraph.from_arrays(ptr, dst, old, k)
    z, p, work = graph.solve_array(cost, 10000000, tolerance=tolerance)
    assert z is not None
    assert np.array_equal(np.bincount(z, minlength=k), cap)
    objective = cost.reshape(n, k)[np.arange(n), z].sum()
    bound = (cost.reshape(n, k)-p).min(axis=1).sum()+p@cap
    exact = graph.solve_array(cost, 10000000, tolerance=0.0)[0]
    optimum = cost.reshape(n, k)[np.arange(n), exact].sum()
    assert bound <= optimum+1e-8 <= objective+1e-8
    # Each changed row uses at most two residual arcs.
    eps = np.ceil(tolerance*(2*k+1))/(2*k+1)
    assert objective-optimum <= 2*n*eps+1e-8


@pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf")])
def test_invalid_transport_tolerance(tolerance):
    with pytest.raises(ValueError, match="transport_tolerance"):
        solve_sparse([0, 1], [0], [1.0], [0], [1], [1], 0,
                     transport_tolerance=tolerance)


@pytest.mark.parametrize("seed", range(10))
def test_approximate_budgeted_assignment(seed):
    import itertools

    rng = np.random.default_rng(seed)
    n, k = 6, 3
    old = np.arange(n, dtype=np.int64) % k
    a = rng.integers(0, 5, n)
    d = rng.normal(size=(n, k))*10
    budget = 5
    feasible = [z for z in set(itertools.permutations(old))
                if a[np.asarray(z) != old].sum() <= budget]
    optimum = min(d[np.arange(n), z].sum() for z in feasible)
    r = solve_sparse(np.arange(0, n*k+1, k), np.tile(np.arange(k), n),
                     d.ravel(), old, a, [2]*k, budget,
                     transport_tolerance=0.5, recover_cycles=True)
    assert r.lower_bound <= optimum+1e-7 <= r.objective+1e-7
    assert r.migration == a[r.labels != old].sum() <= budget
    assert np.array_equal(np.bincount(r.labels, minlength=k), [2]*k)
    assert np.isclose(r.objective, d[np.arange(n), r.labels].sum())


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("tolerance", [0.0, 0.5])
def test_secant_budgeted_bounds(seed, tolerance):
    import itertools

    rng = np.random.default_rng(seed)
    n, k = 6, 3
    old = np.arange(n, dtype=np.int64) % k
    a = rng.integers(seed % 2, 5, n)
    d = rng.normal(size=(n, k))*10
    budget = int(a.sum()//3)
    feasible = [z for z in set(itertools.permutations(old))
                if a[np.asarray(z) != old].sum() <= budget]
    optimum = min(d[np.arange(n), z].sum() for z in feasible)
    r = solve_sparse(np.arange(0, n*k+1, k), np.tile(np.arange(k), n),
                     d.ravel(), old, a, [2]*k, budget,
                     multiplier_search="secant", transport_tolerance=tolerance,
                     recover_cycles=True, gap_target=0.005)
    assert r.lower_bound <= optimum+1e-7 <= r.objective+1e-7
    assert r.migration == a[r.labels != old].sum() <= budget
    assert np.array_equal(np.bincount(r.labels, minlength=k), [2]*k)
    assert np.isclose(r.objective, d[np.arange(n), r.labels].sum())


@pytest.mark.parametrize("budget", [0, 1, 2, 3, 4])
def test_secant_budget_extremes(budget):
    r = solve_sparse([0, 2, 4, 6, 8], [0, 1, 0, 1, 2, 3, 2, 3],
                     [10., 0., 0., 10., 10., 0., 0., 10.],
                     [0, 1, 2, 3], [1]*4, [1]*4, budget,
                     multiplier_search="secant", recover_cycles=True)
    optimum = 40-20*(budget//2)
    assert r.lower_bound <= optimum+1e-8 <= r.objective+1e-8
    assert r.migration <= budget


def test_secant_work_limit():
    r = solve_sparse([0, 2, 4], [0, 1, 0, 1], [4., 0., 0., 4.],
                     [0, 1], [1, 1], [1, 1], 1,
                     multiplier_search="secant", work_limit=1)
    assert r.status == "work_limit" and r.work == 1
    assert r.labels.tolist() == [0, 1]


def test_invalid_multiplier_search():
    with pytest.raises(ValueError, match="multiplier_search"):
        solve_sparse([0, 1], [0], [1.], [0], [1], [1], 0,
                     multiplier_search="unknown")


def test_sparse_initial_solution_work_limit():
    r = solve_sparse([0, 2, 4], [0, 1, 0, 1], [4., 0., 0., 4.],
                     [0, 1], [1, 1], [1, 1], 2,
                     initial_solution=[1, 0], work_limit=1)
    assert r.labels.tolist() == [1, 0]
    assert r.objective == 0
    assert r.initial_objective == 8
    assert r.migration == 2
    assert r.lower_bound <= r.objective


@pytest.mark.parametrize("start,budget", [([0, 0], 2), ([1, 0], 1), ([0, 2], 2)])
def test_sparse_invalid_initial_solution(start, budget):
    with pytest.raises(ValueError, match="initial_solution"):
        solve_sparse([0, 2, 4], [0, 1, 0, 1], [4., 0., 0., 4.],
                     [0, 1], [1, 1], [1, 1], budget, initial_solution=start)


def test_sparse_initial_solution_missing_edge():
    with pytest.raises(ValueError, match="initial_solution"):
        solve_sparse([0, 1, 2], [0, 1], [4., 4.],
                     [0, 1], [1, 1], [1, 1], 2, initial_solution=[1, 0])


@pytest.mark.parametrize("hint", [-1.0, float("nan"), float("inf")])
def test_invalid_initial_multiplier(hint):
    with pytest.raises(ValueError, match="initial_multiplier"):
        solve_sparse([0, 2, 4], [0, 1, 0, 1], [4., 0., 0., 4.],
                     [0, 1], [1, 1], [1, 1], 2, initial_multiplier=hint)


@pytest.mark.parametrize("search", ["bisection", "secant"])
def test_sparse_initial_multiplier(search):
    r = solve_sparse([0, 2, 4, 6, 8], [0, 1, 0, 1, 2, 3, 2, 3],
                     [10., 0., 0., 10., 10., 0., 0., 10.],
                     [0, 1, 2, 3], [1]*4, [1]*4, 2,
                     initial_multiplier=8.0, multiplier_search=search,
                     recover_cycles=True)
    assert r.objective == 20
    assert r.migration == 2
    assert r.initial_objective == 40
    assert r.lower_bound <= 20+1e-8


@pytest.mark.parametrize("seed", range(12))
def test_native_dual_seed(seed):
    from imci.assign._native import TransportGraph

    rng = np.random.default_rng(seed)
    n, k = 20, 5
    old = np.arange(n, dtype=np.int64) % k
    ptr = np.arange(0, n*k+1, k, dtype=np.int64)
    dst = np.tile(np.arange(k, dtype=np.int64), n)
    costs = rng.integers(-100, 101, n*k, dtype=np.int64)
    cap = np.bincount(old, minlength=k)
    reference = TransportGraph.from_arrays(ptr, dst, old, k)
    z, p, _ = reference.solve_array(costs, 10000000)
    assert z is not None
    optimum = costs.reshape(n, k)[np.arange(n), z].sum()
    graph = TransportGraph.from_arrays(ptr, dst, old, k)
    for hint in (p, rng.normal(size=k)*100, p+10000.0):
        candidate, potential, _ = graph.solve_array(
            costs, 10000000, seed=hint.tolist(),
        )
        assert candidate is not None
        assert np.array_equal(np.bincount(candidate, minlength=k), cap)
        assert costs.reshape(n, k)[np.arange(n), candidate].sum() == optimum
        bound = (costs.reshape(n, k)-potential).min(axis=1).sum()+potential@cap
        assert bound <= optimum+1e-8


@pytest.mark.parametrize("hint", [[1.0], [1.0, float("nan")], [0.0, float("inf")]])
def test_invalid_initial_potential(hint):
    with pytest.raises(ValueError, match="initial_potential"):
        solve_sparse([0, 2, 4], [0, 1, 0, 1], [4., 0., 0., 4.],
                     [0, 1], [1, 1], [1, 1], 2, initial_potential=hint)


@pytest.mark.parametrize("seed", range(12))
def test_rescaled_sparse_potentials(seed):
    import itertools

    rng = np.random.default_rng(seed)
    n, k = 6, 3
    old = np.arange(n, dtype=np.int64) % k
    a = rng.integers(1, 5, n)
    d = rng.integers(-100, 100, (n, k)).astype(float)
    budget = int(a.sum()//3)
    feasible = [z for z in set(itertools.permutations(old))
                if a[np.asarray(z) != old].sum() <= budget]
    optimum = min(d[np.arange(n), z].sum() for z in feasible)
    r = solve_sparse(np.arange(0, n*k+1, k), np.tile(np.arange(k), n),
                     d.ravel(), old, a, [2]*k, budget,
                     initial_potential=rng.normal(size=k)*10,
                     rescale_potentials=True, multiplier_search="secant",
                     recover_cycles=True)
    assert r.lower_bound <= optimum+1e-7 <= r.objective+1e-7
    assert r.migration == a[r.labels != old].sum() <= budget
    assert np.array_equal(np.bincount(r.labels, minlength=k), [2]*k)
    assert np.isclose(r.objective, d[np.arange(n), r.labels].sum())


def test_seeded_transport_work_limit():
    from imci.assign._native import TransportGraph

    ptr = np.array([0, 2, 4], dtype=np.int64)
    dst = np.array([0, 1, 0, 1], dtype=np.int64)
    old = np.array([0, 1], dtype=np.int64)
    costs = np.array([4, 0, 0, 4], dtype=np.int64)
    graph = TransportGraph.from_arrays(ptr, dst, old, 2)
    assert graph.solve_array(costs, 1, seed=[0.0, 1.0])[0] is None
    assert graph.solve_array(costs, 100000, seed=[0.0, 1.0])[0].tolist() == [1, 0]


def test_transport_phase_checkpoint():
    from imci.assign._native import TransportGraph

    rng = np.random.default_rng(42)
    n, k = 40, 8
    old = np.arange(n, dtype=np.int64) % k
    ptr = np.arange(0, n*k+1, k, dtype=np.int64)
    dst = np.tile(np.arange(k, dtype=np.int64), n)
    costs = rng.integers(-100000, 100001, n*k, dtype=np.int64)
    reference = TransportGraph.from_arrays(ptr, dst, old, k)
    exact, _, total = reference.solve_array(costs, 10000000)
    assert exact is not None
    optimum = costs.reshape(n, k)[np.arange(n), exact].sum()
    cap = np.bincount(old, minlength=k)
    found = False
    for limit in (total//4, total//2, total*3//4):
        graph = TransportGraph.from_arrays(ptr, dst, old, k)
        plain, _, used = graph.solve_array(costs, limit)
        assert plain is None and used == limit
        z, potential, used = graph.solve_array(costs, limit, save_phases=True)
        assert used == limit
        if z is None:
            continue
        found = True
        assert np.array_equal(np.bincount(z, minlength=k), cap)
        objective = costs.reshape(n, k)[np.arange(n), z].sum()
        bound = (costs.reshape(n, k)-potential).min(axis=1).sum()+potential@cap
        assert bound <= optimum+1e-8 <= objective+1e-8
        final, _, _ = graph.solve_array(costs, 10000000)
        assert costs.reshape(n, k)[np.arange(n), final].sum() == optimum
    assert found


def test_transport_checkpoint_before_first_phase():
    from imci.assign._native import TransportGraph

    ptr = np.array([0, 2, 4], dtype=np.int64)
    dst = np.array([0, 1, 0, 1], dtype=np.int64)
    old = np.array([0, 1], dtype=np.int64)
    costs = np.array([4, 0, 0, 4], dtype=np.int64)
    graph = TransportGraph.from_arrays(ptr, dst, old, 2)
    z, p, work = graph.solve_array(costs, 1, save_phases=True)
    assert z is None and p.size == 0 and work == 1
    assert graph.solve_array(costs, 100000)[0].tolist() == [1, 0]


@pytest.mark.parametrize("seed", range(8))
def test_sparse_checkpoint_bounds(seed):
    import itertools

    rng = np.random.default_rng(seed)
    n, k = 6, 3
    old = np.arange(n, dtype=np.int64) % k
    a = rng.integers(1, 5, n)
    d = rng.normal(size=(n, k))*100
    budget = 5
    feasible = [z for z in set(itertools.permutations(old))
                if a[np.asarray(z) != old].sum() <= budget]
    optimum = min(d[np.arange(n), z].sum() for z in feasible)
    r = solve_sparse(np.arange(0, n*k+1, k), np.tile(np.arange(k), n),
                     d.ravel(), old, a, [2]*k, budget,
                     save_phases=True, recover_cycles=True, work_limit=3000)
    assert r.lower_bound <= optimum+1e-7 <= r.objective+1e-7
    assert r.migration == a[r.labels != old].sum() <= budget
    assert np.array_equal(np.bincount(r.labels, minlength=k), [2]*k)
    assert r.work <= 3000


@pytest.mark.parametrize("seed", range(16))
def test_dual_threshold_coordinate_optimum(seed):
    from imci.assign import _dual_threshold

    rng = np.random.default_rng(seed)
    n, k = 20, 5
    old = np.arange(n, dtype=np.int64) % k
    a = rng.integers(0, 5, n, dtype=np.int64)
    d = rng.normal(size=(n, k))
    p = rng.normal(size=k)
    ptr = np.arange(0, n*k+1, k, dtype=np.int64)
    dst = np.tile(np.arange(k, dtype=np.int64), n)
    edge_ids = np.arange(n)*k+old
    r = a[:, None]*(np.arange(k) != old[:, None])
    adjusted = d-p
    positive = a > 0
    gains = (adjusted[np.arange(n), old][positive]-adjusted.min(axis=1)[positive])/a[positive]
    for budget in (0, int(a.sum()//5), int(a.sum()), int(a.sum()+5)):
        lam = _dual_threshold(d.ravel(), dst, ptr, edge_ids, a, budget, p)
        assert lam >= 0
        def value(mult):
            return float((adjusted+mult*r).min(axis=1).sum()-mult*budget)
        exact = max(value(q) for q in np.r_[0., gains])
        assert np.isclose(value(lam), exact, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("seed", range(16))
def test_refined_multiplier_budgeted_bounds(seed):
    d, a, old, ptr, dst = instance(seed)
    budget = int(a.sum()//3)
    feasible = [z for z in set(itertools.permutations(old))
                if a[np.asarray(z) != old].sum() <= budget]
    optimum = min(d[np.arange(len(old)), z].sum() for z in feasible)
    r = solve_sparse(ptr, dst, d.ravel(), old, a, [2]*3, budget,
                     refine_multiplier=True, multiplier_search="secant",
                     initial_potential=[-1., 0., 1.], recover_cycles=True,
                     transport_tolerance=0.05, save_phases=True)
    assert r.lower_bound <= optimum+1e-7 <= r.objective+1e-7
    assert r.migration == a[r.labels != old].sum() <= budget
    assert np.array_equal(np.bincount(r.labels, minlength=3), [2]*3)
    q = d+r.multiplier*a[:, None]*(np.arange(3) != old[:, None])
    witness = (q-r.dual_potential).min(axis=1).sum()+2*r.dual_potential.sum()-r.multiplier*budget
    assert np.isclose(r.lower_bound, witness, atol=1e-7)
