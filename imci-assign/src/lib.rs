mod vectors;
mod recovery;
mod csr;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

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

// Reverse shortest paths to deficit nodes in the residual graph.
// For an epsilon-optimal residual arc, floor(r/eps)+1 is nonnegative.
// Subtracting epsilon times the shortest-path labels preserves epsilon
// optimality and creates admissible paths to deficits.
fn global_prices(g: &[Vec<Edge>], p: &mut [i128], excess: &[i64],
                 eps: i128, work: &mut u64, limit: u64) -> Result<(), &'static str> {
    let v = g.len();
    let mut dist = vec![i128::MAX; v];
    let mut heap = BinaryHeap::new();
    for u in 0..v {
        if excess[u] < 0 {
            dist[u] = 0;
            heap.push(Reverse((0i128,u)));
        }
    }
    while let Some(Reverse((d,u))) = heap.pop() {
        spend(work,limit)?;
        if d != dist[u] { continue; }
        for e in &g[u] {
            spend(work,limit)?;
            let w = e.to;
            let back = g[w][e.rev];
            if back.cap == 0 { continue; }
            let r = reduced(back,w,p);
            if r < -eps { return Err("epsilon invariant failed"); }
            let length = r.div_euclid(eps)+1;
            let nd = d.checked_add(length).ok_or("distance overflow")?;
            if nd < dist[w] {
                dist[w] = nd;
                heap.push(Reverse((nd,w)));
            }
        }
    }
    let max_dist = dist.iter().copied().filter(|&d| d != i128::MAX).max().unwrap_or(0);
    for u in 0..v {
        spend(work,limit)?;
        if dist[u] == i128::MAX && excess[u] > 0 {
            return Err("active node cannot reach deficit");
        }
        let d = if dist[u] == i128::MAX { max_dist } else { dist[u] };
        let delta = eps.checked_mul(d).ok_or("price overflow")?;
        p[u] = p[u].checked_sub(delta).ok_or("price overflow")?;
        if p[u].unsigned_abs() > (1u128 << 110) { return Err("price overflow"); }
    }
    Ok(())
}

fn assignment_labels(g: &[Vec<Edge>], n: usize) -> Result<Vec<usize>, &'static str> {
    let mut labels = Vec::with_capacity(n);
    for edges in &g[..n] {
        let mut chosen = edges.iter().filter(|e| e.cap == 0);
        let e = chosen.next().ok_or("missing assignment")?;
        if chosen.next().is_some() { return Err("multiple assignments"); }
        labels.push(e.to-n);
    }
    Ok(labels)
}

type Checkpoint = Option<(Vec<usize>, Vec<i128>)>;

// Scaling by 2 min(n,k)+1 makes final 1-optimality sufficient for
// integer optimality: a simple residual cycle contains at most 2 min(n,k) arcs.
fn optimize(
    g: &mut [Vec<Edge>], p: &mut [i128], n: usize,
    mut eps: i128, stop: i128, work: &mut u64, limit: u64,
    save_phases: bool, checkpoint: &mut Checkpoint,
) -> Result<Vec<usize>, &'static str> {
    let v = g.len();
    let mut excess = vec![0i64; v];
    let update_interval = (g.iter().map(|e| e.len() as u64).sum::<u64>()).saturating_mul(8).max(1);
    loop {
        eps = ((eps+3)/4).max(stop);
        for u in 0..v {
            for ix in 0..g[u].len() {
                spend(work, limit)?;
                let e = g[u][ix];
                if e.cap > 0 && reduced(e,u,p) < 0 {
                    push(g,&mut excess,u,ix,e.cap);
                }
            }
        }
        if excess.iter().any(|&x| x > 0) {
            global_prices(g,p,&excess,eps,work,limit)?;
        }
        let mut last_update = *work;
        let mut active: VecDeque<usize> = (0..v).filter(|&u| excess[u]>0).collect();
        let mut cur = vec![0usize; v];
        while let Some(u) = active.pop_front() {
            while excess[u] > 0 {
                if *work - last_update >= update_interval {
                    global_prices(g,p,&excess,eps,work,limit)?;
                    cur.fill(0);
                    last_update = *work;
                }
                spend(work,limit)?;
                if cur[u] == g[u].len() {
                    let mut best = None::<i128>;
                    for &e in &g[u] {
                        spend(work,limit)?;
                        if e.cap > 0 {
                            let r = reduced(e,u,p);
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
                if e.cap > 0 && reduced(e,u,p) < 0 {
                    let before = excess[e.to];
                    let f = excess[u].min(e.cap);
                    push(g,&mut excess,u,cur[u],f);
                    if before <= 0 && excess[e.to] > 0 { active.push_back(e.to); }
                } else { cur[u] += 1; }
            }
        }
        if excess.iter().any(|&x| x != 0) { return Err("nonzero residual excess"); }
        if eps == stop { break; }
        if save_phases {
            // Reserve a complete edge scan before copying a feasible phase.
            let edges = g[..n].iter().map(|row| row.len() as u64).sum::<u64>();
            if edges > limit-*work {
                *work = limit;
                return Err("work limit");
            }
            *work += edges;
            *checkpoint = Some((assignment_labels(g,n)?, p.to_vec()));
        }
    }
    assignment_labels(g,n)
}

#[pyclass]
struct TransportGraph {
    g: Vec<Vec<Edge>>,
    p: Vec<i128>,
    labels: Vec<usize>,
    n: usize,
    k: usize,
    edges: usize,
}

impl TransportGraph {
    fn build(ptr: &[usize], dst: &[usize], initial: &[usize], k: usize)
        -> Result<Self, &'static str> {
        let n = initial.len();
        let v = n.checked_add(k).ok_or("size overflow")?;
        if n == 0 || k == 0 || v > i32::MAX as usize || ptr.len() != n+1
            || ptr[0] != 0 || ptr[n] != dst.len()
            || ptr.windows(2).any(|p| p[0] >= p[1])
            || initial.iter().any(|&j| j >= k) {
            return Err("invalid graph");
        }
        let mut degree = vec![0usize; k];
        for &j in dst {
            if j >= k { return Err("invalid destination"); }
            degree[j] += 1;
        }
        let mut g = Vec::with_capacity(v);
        for p in ptr.windows(2) { g.push(Vec::<Edge>::with_capacity(p[1]-p[0])); }
        for d in degree { g.push(Vec::<Edge>::with_capacity(d)); }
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
                let t = n+j;
                let (f, r) = (g[i].len(), g[t].len());
                g[i].push(Edge { to:t, rev:r, cap:1-used, cost:0 });
                g[t].push(Edge { to:i, rev:f, cap:used, cost:0 });
            }
            if !found { return Err("initial edge missing"); }
        }
        Ok(Self { g, p:vec![0;v], labels:initial.to_vec(), n, k, edges:dst.len() })
    }

    fn restore(&mut self) {
        for i in 0..self.n {
            for ix in 0..self.g[i].len() {
                let e = self.g[i][ix];
                let used = i64::from(e.to-self.n == self.labels[i]);
                self.g[i][ix].cap = 1-used;
                self.g[e.to][e.rev].cap = used;
            }
        }
        self.p.fill(0);
    }

    fn run(&mut self, cost: &[i64], limit: u64, warm_prices: bool, tolerance: f64,
           seed: Option<&[f64]>, save_phases: bool)
        -> Result<(Option<Vec<usize>>, Vec<f64>, u64), &'static str> {
        if !tolerance.is_finite() || !(0.0..=1e12).contains(&tolerance)
            || limit == 0 || limit > 1_000_000_000_000 || cost.len() != self.edges
            || cost.iter().any(|&c| !(-1_000_000_000_000..=1_000_000_000_000).contains(&c)) {
            return Err("invalid costs or controls");
        }
        let scale = 2 * self.n.min(self.k) as i128 + 1;
        let stop = ((tolerance * scale as f64).ceil() as i128).max(1);
        if let Some(seed) = seed {
            if seed.len() != self.k || seed.iter().any(|v| !v.is_finite()) {
                return Err("invalid initial potentials");
            }
            let dest = seed.iter().map(|&v| (v-seed[0])*scale as f64)
                .collect::<Vec<_>>();
            if dest.iter().any(|v| !v.is_finite() || v.abs() > (1u128 << 100) as f64) {
                return Err("initial potential overflow");
            }
            for (p, value) in self.p[self.n..].iter_mut().zip(dest) {
                *p = value.round() as i128;
            }
        } else if !warm_prices {
            self.p.fill(0);
        } else {
            // Center prices before reusing them; differences are unchanged.
            let origin = self.p[self.n];
            for x in &mut self.p { *x -= origin; }
            if self.p.iter().any(|x| x.unsigned_abs() > (1u128 << 109)) {
                self.p.fill(0);
            }
        }
        let mut pos = 0;
        let mut eps = 1i128;
        for i in 0..self.n {
            let mut minimum = i128::MAX;
            let mut chosen = None;
            for ix in 0..self.g[i].len() {
                let e = self.g[i][ix];
                let c = i128::from(cost[pos]) * scale;
                pos += 1;
                self.g[i][ix].cost = c;
                self.g[e.to][e.rev].cost = -c;
                if seed.is_some() {
                    let q = c-self.p[e.to];
                    minimum = minimum.min(q);
                    if e.cap == 0 { chosen = Some(q); }
                } else {
                    let r = c + self.p[i] - self.p[e.to];
                    let residual = if e.cap > 0 { r } else { -r };
                    eps = eps.max(-residual);
                }
            }
            if seed.is_some() {
                let chosen = chosen.ok_or("missing assignment")?;
                let gap = chosen-minimum;
                // Balance the violations on the chosen reverse arc and
                // the cheapest forward arc using the row potential.
                self.p[i] = -chosen+gap/2;
                eps = eps.max((gap+1)/2);
            }
        }
        let mut work = 0;
        let mut checkpoint = None;
        match optimize(&mut self.g, &mut self.p, self.n, eps, stop, &mut work, limit,
                       save_phases, &mut checkpoint) {
            Ok(z) => {
                self.labels.clone_from(&z);
                let prices = (0..self.k)
                    .map(|j| (self.p[self.n+j]-self.p[self.n]) as f64 / scale as f64)
                    .collect();
                Ok((Some(z), prices, work))
            }
            Err(e) => {
                // A failed solve may have an infeasible residual flow. Restore
                // the last completed feasible assignment before allowing reuse.
                if e == "work limit" {
                    if let Some((z, p)) = checkpoint {
                        self.labels.clone_from(&z);
                        self.restore();
                        self.p = p;
                        let prices = (0..self.k)
                            .map(|j| (self.p[self.n+j]-self.p[self.n]) as f64 / scale as f64)
                            .collect();
                        return Ok((Some(z), prices, work));
                    }
                }
                self.restore();
                if e == "work limit" { Ok((None, Vec::new(), work)) } else { Err(e) }
            }
        }
    }
}

fn error(e: &'static str) -> PyErr {
    if e == "work limit" { PyRuntimeError::new_err(e) } else { PyValueError::new_err(e) }
}

fn unsigned_array(a: PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    a.as_array().iter().map(|&v| {
        usize::try_from(v).map_err(|_| PyValueError::new_err("invalid index"))
    }).collect()
}

#[pymethods]
impl TransportGraph {
    #[new]
    fn new(ptr: Vec<usize>, dst: Vec<usize>, initial: Vec<usize>, k: usize) -> PyResult<Self> {
        Self::build(&ptr, &dst, &initial, k).map_err(error)
    }

    #[staticmethod]
    fn from_arrays(
        py: Python<'_>, ptr: PyReadonlyArray1<'_, i64>,
        dst: PyReadonlyArray1<'_, i64>, initial: PyReadonlyArray1<'_, i64>,
        k: usize,
    ) -> PyResult<Self> {
        let ptr = unsigned_array(ptr)?;
        let dst = unsigned_array(dst)?;
        let initial = unsigned_array(initial)?;
        py.allow_threads(move || Self::build(&ptr, &dst, &initial, k)).map_err(error)
    }

    #[pyo3(signature = (cost, work_limit, warm_prices=true, tolerance=0.0, seed=None, save_phases=false))]
    fn solve_array<'py>(
        &mut self, py: Python<'py>, cost: PyReadonlyArray1<'py, i64>,
        work_limit: u64, warm_prices: bool, tolerance: f64, seed: Option<Vec<f64>>, save_phases: bool,
    ) -> PyResult<(Option<Bound<'py, PyArray1<i64>>>, Bound<'py, PyArray1<f64>>, u64)> {
        let cost: Vec<i64> = cost.as_array().iter().copied().collect();
        let (labels, prices, work) = py.allow_threads(
            move || self.run(&cost, work_limit, warm_prices, tolerance, seed.as_deref(), save_phases)
        ).map_err(error)?;
        let labels = labels.map(|z| {
            z.into_iter().map(|j| j as i64).collect::<Vec<_>>().into_pyarray(py)
        });
        Ok((labels, prices.into_pyarray(py), work))
    }

    #[pyo3(signature = (cost, work_limit, warm_prices=true))]
    fn solve(&mut self, py: Python<'_>, cost: Vec<i64>, work_limit: u64, warm_prices: bool)
        -> PyResult<(Option<Vec<usize>>, Vec<f64>, u64)> {
        py.allow_threads(move || self.run(&cost, work_limit, warm_prices, 0.0, None, false)).map_err(error)
    }
}

#[pyfunction]
fn transport(
    py: Python<'_>, ptr: Vec<usize>, dst: Vec<usize>, cost: Vec<i64>,
    initial: Vec<usize>, k: usize, work_limit: u64,
) -> PyResult<(Vec<usize>, Vec<f64>, u64)> {
    py.allow_threads(move || {
        let mut graph = TransportGraph::build(&ptr, &dst, &initial, k)?;
        let (z, prices, work) = graph.run(&cost, work_limit, false, 0.0, None, false)?;
        Ok((z.ok_or("work limit")?, prices, work))
    }).map_err(error)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TransportGraph>()?;
    m.add_class::<vectors::VectorCosts>()?;
    m.add_function(wrap_pyfunction!(transport,m)?)?;
    m.add_function(wrap_pyfunction!(recovery::recover_cycles,m)?)?;
    m.add_function(wrap_pyfunction!(csr::merge_csr,m)?)?;
    Ok(())
}
