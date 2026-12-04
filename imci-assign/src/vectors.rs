use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::thread;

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
type Chunk = (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>);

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
        &self, width: usize, potential: &[f64], multiplier: f64, workers: usize,
    ) -> Result<Scan, &'static str> {
        if width == 0 || width > self.k || potential.len() != self.k
            || potential.iter().any(|v| !v.is_finite())
            || !multiplier.is_finite() || multiplier < 0.0 || workers > 256 {
            return Err("invalid candidate scan controls");
        }
        let n = self.old.len();
        let workers = if workers == 0 {
            thread::available_parallelism().map_or(1, |v| v.get()).min(256)
        } else {
            workers
        }.min(n);
        let chunk = n.div_ceil(workers);
        let parts = if workers == 1 {
            vec![self.scan_range(0,n,width,potential,multiplier)?]
        } else {
            thread::scope(|scope| {
                let mut tasks = Vec::new();
                for start in (0..n).step_by(chunk) {
                    let end = (start+chunk).min(n);
                    tasks.push(scope.spawn(move || {
                        self.scan_range(start,end,width,potential,multiplier)
                    }));
                }
                let mut parts = Vec::with_capacity(tasks.len());
                for task in tasks {
                    parts.push(task.join().map_err(|_| "candidate worker panicked")??);
                }
                Ok::<_, &'static str>(parts)
            })?
        };
        let size = parts.iter().try_fold(0usize, |total, part| {
            total.checked_add(part.1.len()).ok_or("candidate size overflow")
        })?;
        let mut ptr = Vec::with_capacity(n+1);
        let mut dst = Vec::with_capacity(size);
        let mut costs = Vec::with_capacity(size);
        let mut sum = 0.0;
        let mut correction = 0.0;
        ptr.push(0);
        // Accumulate in input row order, independent of the worker count.
        for (local_ptr, local_dst, local_costs, minima) in parts {
            let offset = dst.len();
            ptr.extend(local_ptr.into_iter().skip(1).map(|p| offset+p));
            dst.extend(local_dst);
            costs.extend(local_costs);
            for minimum in minima {
                let y = minimum-correction;
                let next = sum+y;
                correction = (next-sum)-y;
                sum = next;
            }
        }
        if !sum.is_finite() { return Err("bound overflow"); }
        Ok((ptr,dst,costs,sum))
    }

    fn scan_range(
        &self, start: usize, end: usize, width: usize,
        potential: &[f64], multiplier: f64,
    ) -> Result<Chunk, &'static str> {
        let n = end-start;
        let size = n.checked_mul(width.saturating_add(1).min(self.k))
            .ok_or("candidate size overflow")?;
        let mut ptr = Vec::with_capacity(n+1);
        let mut dst = Vec::with_capacity(size);
        let mut costs = Vec::with_capacity(size);
        let mut minima = Vec::with_capacity(n);
        let mut heap = BinaryHeap::<Candidate>::with_capacity(width);
        let mut row = Vec::<Candidate>::with_capacity(width+1);
        ptr.push(0);
        for i in start..end {
            let x = &self.x[i*self.dim..(i+1)*self.dim];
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
            minima.push(minimum);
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
        Ok((ptr,dst,costs,minima))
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

    #[pyo3(signature = (width, potential, multiplier, workers=1))]
    fn scan_arrays<'py>(
        &self, py: Python<'py>, width: usize, potential: Vec<f64>,
        multiplier: f64, workers: usize,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>, f64)> {
        let (ptr, dst, costs, lower) = py.allow_threads(|| {
            self.scan_impl(width, &potential, multiplier, workers)
        }).map_err(PyValueError::new_err)?;
        let ptr = ptr.into_iter().map(|p| p as i64).collect::<Vec<_>>();
        let dst = dst.into_iter().map(|j| j as i64).collect::<Vec<_>>();
        Ok((ptr.into_pyarray(py), dst.into_pyarray(py), costs.into_pyarray(py), lower))
    }

    #[pyo3(signature = (width, potential, multiplier, workers=1))]
    fn scan(&self, py: Python<'_>, width: usize, potential: Vec<f64>, multiplier: f64, workers: usize)
        -> PyResult<Scan> {
        py.allow_threads(|| self.scan_impl(width,&potential,multiplier,workers))
            .map_err(PyValueError::new_err)
    }
}
