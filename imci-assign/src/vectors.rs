use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Copy)]
struct Candidate {
    score: f64,
    index: usize,
    cost: f64,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score).then(self.index.cmp(&other.index))
    }
}

type Scan = (Vec<usize>, Vec<usize>, Vec<f64>, f64);

#[pyclass]
pub struct VectorCosts {
    x: Vec<f64>,
    centers: Vec<f64>,
    old: Vec<usize>,
    weights: Vec<f64>,
    dim: usize,
    k: usize,
}

impl VectorCosts {
    fn scan_impl(
        &self, width: usize, potential: &[f64], multiplier: f64,
    ) -> Result<Scan, &'static str> {
        if width == 0 || width > self.k || potential.len() != self.k
            || potential.iter().any(|v| !v.is_finite())
            || !multiplier.is_finite() || multiplier < 0.0 {
            return Err("invalid candidate scan controls");
        }
        let n = self.old.len();
        let size = n.checked_mul(width.saturating_add(1).min(self.k))
            .ok_or("candidate size overflow")?;
        let mut ptr = Vec::with_capacity(n+1);
        let mut dst = Vec::with_capacity(size);
        let mut costs = Vec::with_capacity(size);
        let mut sum = 0.0;
        let mut correction = 0.0;
        let mut heap = BinaryHeap::<Candidate>::with_capacity(width);
        let mut row = Vec::<Candidate>::with_capacity(width+1);
        ptr.push(0);
        for (i,x) in self.x.chunks_exact(self.dim).enumerate() {
            heap.clear();
            let historical = self.old[i];
            let mut historical_edge = None;
            let mut minimum = f64::INFINITY;
            for (j,c) in self.centers.chunks_exact(self.dim).enumerate() {
                let cost: f64 = x.iter().zip(c).map(|(&a,&b)| {
                    let delta = a-b;
                    delta*delta
                }).sum();
                let penalty = if j == historical { 0.0 } else { multiplier*self.weights[i] };
                let score = cost+penalty-potential[j];
                if !cost.is_finite() || !score.is_finite() {
                    return Err("distance or reduced cost overflow");
                }
                minimum = minimum.min(score);
                let candidate = Candidate { score, index:j, cost };
                if j == historical { historical_edge = Some(candidate); }
                if heap.len() < width {
                    heap.push(candidate);
                } else if candidate < *heap.peek().unwrap() {
                    *heap.peek_mut().unwrap() = candidate;
                }
            }
            // Compensated sum of full-domain row minima.
            let y = minimum-correction;
            let next = sum+y;
            correction = (next-sum)-y;
            sum = next;
            row.clear();
            row.extend(heap.drain());
            if !row.iter().any(|e| e.index == historical) {
                row.push(historical_edge.ok_or("historical edge missing")?);
            }
            row.sort_unstable_by_key(|e| e.index);
            for e in &row {
                dst.push(e.index);
                costs.push(e.cost);
            }
            ptr.push(dst.len());
        }
        if !sum.is_finite() { return Err("bound overflow"); }
        Ok((ptr,dst,costs,sum))
    }
}

#[pymethods]
impl VectorCosts {
    #[new]
    fn new(
        x: PyReadonlyArray2<'_, f64>, centers: PyReadonlyArray2<'_, f64>,
        old: Vec<usize>, weights: Vec<f64>,
    ) -> PyResult<Self> {
        let x = x.as_array();
        let c = centers.as_array();
        let (n,dim) = x.dim();
        let (k,cdim) = c.dim();
        if n == 0 || k == 0 || dim == 0 || dim != cdim
            || old.len() != n || weights.len() != n
            || old.iter().any(|&j| j >= k)
            || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
            || x.iter().chain(c.iter()).any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("invalid vector inputs"));
        }
        // Own the data before releasing the GIL during scans.
        Ok(Self {
            x:x.iter().copied().collect(), centers:c.iter().copied().collect(),
            old, weights, dim, k,
        })
    }

    fn scan(&self, py: Python<'_>, width: usize, potential: Vec<f64>, multiplier: f64)
        -> PyResult<Scan> {
        py.allow_threads(|| self.scan_impl(width,&potential,multiplier))
            .map_err(PyValueError::new_err)
    }
}
