use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

struct Cycle {
    rows: Vec<usize>,
    delta: f64,
    migration: i64,
}

// The difference of two equal-occupancy assignments is a balanced
// directed multigraph on destinations. Each directed cycle preserves
// occupancy when its rows are reassigned together.
fn recover(
    incumbent: &[usize], proposed: &[usize], old: &[usize],
    weights: &[i64], delta: &[f64], k: usize, budget: i64,
) -> Result<Vec<usize>, &'static str> {
    let n = incumbent.len();
    if k == 0 || n == 0 || proposed.len() != n || old.len() != n
        || weights.len() != n || delta.len() != n || budget < 0
        || incumbent.iter().chain(proposed).chain(old).any(|&j| j >= k)
        || weights.iter().any(|&a| a < 0)
        || delta.iter().any(|d| !d.is_finite()) {
        return Err("invalid recovery inputs");
    }
    let total = weights.iter().try_fold(0i64, |s, &a| s.checked_add(a))
        .ok_or("migration overflow")?;
    if total > (1i64 << 53) { return Err("migration overflow"); }
    let mut migration = (0..n).filter(|&i| incumbent[i] != old[i])
        .map(|i| weights[i]).sum::<i64>();
    if migration > budget { return Err("infeasible recovery incumbent"); }
    let mut outgoing = vec![Vec::<usize>::new(); k];
    let mut balance = vec![0i64; k];
    for i in 0..n {
        let u = incumbent[i];
        let v = proposed[i];
        if u != v {
            outgoing[u].push(i);
            balance[u] += 1;
            balance[v] -= 1;
        }
    }
    if balance.iter().any(|&b| b != 0) {
        return Err("unequal recovery occupancies");
    }
    let mut cycles = Vec::<Cycle>::new();
    let mut position = vec![usize::MAX; k];
    let mut vertices = Vec::<usize>::new();
    let mut path = Vec::<usize>::new();
    for start in 0..k {
        if outgoing[start].is_empty() { continue; }
        vertices.push(start);
        position[start] = 0;
        while let Some(&u) = vertices.last() {
            if let Some(i) = outgoing[u].pop() {
                let v = proposed[i];
                path.push(i);
                if position[v] == usize::MAX {
                    position[v] = vertices.len();
                    vertices.push(v);
                } else {
                    let begin = position[v];
                    let rows = path.split_off(begin);
                    for w in vertices.drain(begin+1..) {
                        position[w] = usize::MAX;
                    }
                    let mut change = 0.0;
                    let mut moved = 0i64;
                    for &r in &rows {
                        change += delta[r];
                        moved += weights[r] * (
                            i64::from(proposed[r] != old[r])
                            - i64::from(incumbent[r] != old[r])
                        );
                    }
                    if !change.is_finite() { return Err("recovery cost overflow"); }
                    if change < 0.0 {
                        cycles.push(Cycle { rows, delta: change, migration: moved });
                    }
                }
            } else {
                if vertices.len() != 1 || !path.is_empty() {
                    return Err("incomplete recovery cycle");
                }
                position[u] = usize::MAX;
                vertices.pop();
            }
        }
    }

    // Improving cycles that release migration budget come first. The
    // remaining cycles use a gain-per-budget heuristic, not a knapsack
    // optimum. Each row occurs in at most one cycle.
    cycles.sort_by(|a,b| {
        let positive_a = a.migration > 0;
        let positive_b = b.migration > 0;
        positive_a.cmp(&positive_b).then_with(|| {
            if positive_a && positive_b {
                (b.delta / b.migration as f64)
                    .total_cmp(&(a.delta / a.migration as f64)).reverse()
            } else {
                a.delta.total_cmp(&b.delta)
            }
        })
    });
    let mut result = incumbent.to_vec();
    for cycle in cycles {
        if migration + cycle.migration <= budget {
            migration += cycle.migration;
            for r in cycle.rows { result[r] = proposed[r]; }
        }
    }
    Ok(result)
}

#[pyfunction]
pub fn recover_cycles(
    py: Python<'_>, incumbent: Vec<usize>, proposed: Vec<usize>,
    old: Vec<usize>, weights: Vec<i64>, delta: Vec<f64>, k: usize, budget: i64,
) -> PyResult<Vec<usize>> {
    py.allow_threads(move || recover(
        &incumbent, &proposed, &old, &weights, &delta, k, budget,
    )).map_err(PyValueError::new_err)
}
