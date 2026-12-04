use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::VecDeque;

#[derive(Clone, Copy)]
struct Edge {
    to: usize,
    rev: usize,
    cap: i64,
    cost: i128,
}

fn push(g: &mut [Vec<Edge>], excess: &mut [i64], u: usize, ix: usize, f: i64) {
    let e = g[u][ix];
    g[u][ix].cap -= f;
    g[e.to][e.rev].cap += f;
    excess[u] -= f;
    excess[e.to] += f;
}

fn reduced(e: Edge, u: usize, p: &[i128]) -> i128 {
    e.cost + p[u] - p[e.to]
}

fn spend(work: &mut u64, limit: u64) -> Result<(), &'static str> {
    if *work >= limit { return Err("work limit"); }
    *work += 1;
    Ok(())
}

// Feasible-flow epsilon scaling. Costs are scaled by V+1, so a final
// 1-optimal circulation has no negative integer-cost residual cycle.
fn solve(
    ptr: &[usize], dst: &[usize], cost: &[i64], initial: &[usize],
    k: usize, limit: u64,
) -> Result<(Vec<usize>, Vec<f64>, u64), &'static str> {
    let n = initial.len();
    let v = n.checked_add(k).ok_or("size overflow")?;
    if n == 0 || k == 0 || v > i32::MAX as usize || limit == 0
        || limit > 1_000_000_000_000 || ptr.len() != n+1
        || ptr[0] != 0 || ptr[n] != dst.len() || dst.len() != cost.len()
        || ptr.windows(2).any(|p| p[0] >= p[1])
        || initial.iter().any(|&j| j >= k)
        || cost.iter().any(|&c| !(-1_000_000_000_000..=1_000_000_000_000).contains(&c)) {
        return Err("invalid graph or controls");
    }
    let scale = v as i128 + 1;
    let mut g = vec![Vec::<Edge>::new(); v];
    let mut eps = 1i128;
    for i in 0..n {
        let mut found = false;
        let mut prev = None;
        for e in ptr[i]..ptr[i+1] {
            let j = dst[e];
            if j >= k || prev.is_some_and(|p| p >= j) {
                return Err("destinations must be sorted and unique");
            }
            prev = Some(j);
            let used = i64::from(j == initial[i]);
            found |= used == 1;
            let c = i128::from(cost[e]) * scale;
            let t = n+j;
            let (f, r) = (g[i].len(), g[t].len());
            g[i].push(Edge { to:t, rev:r, cap:1-used, cost:c });
            g[t].push(Edge { to:i, rev:f, cap:used, cost:-c });
            eps = eps.max(c.abs());
        }
        if !found { return Err("initial edge missing"); }
    }
    let mut excess = vec![0i64; v];
    let mut p = vec![0i128; v];
    let mut work = 0u64;
    loop {
        eps = ((eps+3)/4).max(1);
        for u in 0..v {
            for ix in 0..g[u].len() {
                spend(&mut work, limit)?;
                let e = g[u][ix];
                if e.cap > 0 && reduced(e,u,&p) < 0 {
                    push(&mut g,&mut excess,u,ix,e.cap);
                }
            }
        }
        let mut active: VecDeque<usize> = (0..v).filter(|&u| excess[u]>0).collect();
        let mut cur = vec![0usize; v];
        while let Some(u) = active.pop_front() {
            while excess[u] > 0 {
                spend(&mut work,limit)?;
                if cur[u] == g[u].len() {
                    let mut best = None::<i128>;
                    for &e in &g[u] {
                        spend(&mut work,limit)?;
                        if e.cap > 0 {
                            let r = reduced(e,u,&p);
                            best = Some(best.map_or(r, |b| b.min(r)));
                        }
                    }
                    let b = best.ok_or("infeasible residual graph")?;
                    if b >= 0 {
                        p[u] = p[u].checked_sub(b.checked_add(eps).ok_or("price overflow")?)
                            .ok_or("price overflow")?;
                        // Conservative bound keeps all subsequent reduced costs representable.
                        if p[u].unsigned_abs() > (1u128 << 110) { return Err("price overflow"); }
                    }
                    cur[u] = 0;
                    continue;
                }
                let e = g[u][cur[u]];
                if e.cap > 0 && reduced(e,u,&p) < 0 {
                    let before = excess[e.to];
                    let f = excess[u].min(e.cap);
                    push(&mut g,&mut excess,u,cur[u],f);
                    if before <= 0 && excess[e.to] > 0 { active.push_back(e.to); }
                } else { cur[u] += 1; }
            }
        }
        if eps == 1 { break; }
    }
    if excess.iter().any(|&x| x != 0) { return Err("nonzero residual excess"); }
    let mut labels = Vec::with_capacity(n);
    for edges in &g[..n] {
        let mut chosen = edges.iter().filter(|e| e.cap == 0);
        let e = chosen.next().ok_or("missing assignment")?;
        if chosen.next().is_some() { return Err("multiple assignments"); }
        labels.push(e.to-n);
    }
    let prices = (0..k).map(|j| (p[n+j]-p[n]) as f64 / scale as f64).collect();
    Ok((labels, prices, work))
}

#[pyfunction]
fn transport(
    py: Python<'_>, ptr: Vec<usize>, dst: Vec<usize>, cost: Vec<i64>,
    initial: Vec<usize>, k: usize, work_limit: u64,
) -> PyResult<(Vec<usize>, Vec<f64>, u64)> {
    py.allow_threads(move || solve(&ptr,&dst,&cost,&initial,k,work_limit))
        .map_err(|e| if e == "work limit" { PyRuntimeError::new_err(e) } else { PyValueError::new_err(e) })
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(transport,m)?)?;
    Ok(())
}
