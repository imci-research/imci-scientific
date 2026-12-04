use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

struct Csr<'a> {
    ptr: &'a [i64],
    dst: &'a [i64],
    cost: &'a [f64],
}

impl Csr<'_> {
    fn validate(&self) -> Result<(), &'static str> {
        if self.ptr.len() < 2 || self.ptr[0] != 0
            || self.ptr.last().copied() != i64::try_from(self.dst.len()).ok()
            || self.cost.len() != self.dst.len()
            || self.ptr.windows(2).any(|p| p[0] >= p[1])
            || self.dst.iter().any(|&j| j < 0)
            || self.cost.iter().any(|v| !v.is_finite()) {
            return Err("invalid CSR graph");
        }
        for p in self.ptr.windows(2) {
            if self.dst[p[0] as usize..p[1] as usize]
                .windows(2).any(|j| j[0] >= j[1]) {
                return Err("destinations must be sorted and unique");
            }
        }
        Ok(())
    }
}

type Arrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);

#[pyfunction]
pub fn merge_csr<'py>(
    py: Python<'py>,
    ap: PyReadonlyArray1<'py, i64>, ad: PyReadonlyArray1<'py, i64>,
    ac: PyReadonlyArray1<'py, f64>, bp: PyReadonlyArray1<'py, i64>,
    bd: PyReadonlyArray1<'py, i64>, bc: PyReadonlyArray1<'py, f64>,
) -> PyResult<Arrays<'py>> {
    let a = Csr { ptr: ap.as_slice()?, dst: ad.as_slice()?, cost: ac.as_slice()? };
    let b = Csr { ptr: bp.as_slice()?, dst: bd.as_slice()?, cost: bc.as_slice()? };
    a.validate().map_err(PyValueError::new_err)?;
    b.validate().map_err(PyValueError::new_err)?;
    if a.ptr.len() != b.ptr.len() {
        return Err(PyValueError::new_err("CSR row counts differ"));
    }
    let limit = a.dst.len().checked_add(b.dst.len())
        .filter(|&v| i64::try_from(v).is_ok())
        .ok_or_else(|| PyValueError::new_err("candidate size overflow"))?;
    let mut ptr = Vec::with_capacity(a.ptr.len());
    let mut dst = Vec::with_capacity(a.dst.len().max(b.dst.len()));
    let mut cost = Vec::with_capacity(dst.capacity());
    ptr.push(0i64);
    // Both rows are sorted. Preserve the first graph's cost at duplicates.
    for i in 0..a.ptr.len()-1 {
        let (mut l, le) = (a.ptr[i] as usize, a.ptr[i+1] as usize);
        let (mut r, re) = (b.ptr[i] as usize, b.ptr[i+1] as usize);
        while l < le || r < re {
            if r == re || (l < le && a.dst[l] <= b.dst[r]) {
                if r < re && a.dst[l] == b.dst[r] { r += 1; }
                dst.push(a.dst[l]);
                cost.push(a.cost[l]);
                l += 1;
            } else {
                dst.push(b.dst[r]);
                cost.push(b.cost[r]);
                r += 1;
            }
        }
        ptr.push(dst.len() as i64);
    }
    debug_assert!(dst.len() <= limit);
    dst.shrink_to_fit();
    cost.shrink_to_fit();
    Ok((ptr.into_pyarray(py), dst.into_pyarray(py), cost.into_pyarray(py)))
}
