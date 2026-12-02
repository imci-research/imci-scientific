use imci_cluster::{Config, Engine, Fit, Outcome};
use numpy::PyReadonlyArray2;
use pyo3::{exceptions::PyValueError, prelude::*};

// Copy strided arrays before releasing the GIL. The native model owns its data.
fn flatten(x: PyReadonlyArray2<'_, f64>, dim: usize) -> PyResult<Vec<f64>> {
    let x = x.as_array();
    if x.ncols() != dim {
        return Err(PyValueError::new_err("inconsistent dimensions"));
    }
    Ok(x.rows().into_iter().flat_map(|r| r.to_vec()).collect())
}

type RawFit = (
    Vec<i64>,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
    Vec<String>,
    Vec<f64>,
    Vec<usize>,
    Vec<usize>,
);
fn raw(fit: Fit) -> RawFit {
    let mut endpoints = Vec::with_capacity(fit.outcomes.len());
    let mut status = Vec::with_capacity(fit.outcomes.len());
    let mut residual = Vec::with_capacity(fit.outcomes.len());
    let mut iterations = Vec::with_capacity(fit.outcomes.len());
    let mut evaluations = Vec::with_capacity(fit.outcomes.len());
    for o in fit.outcomes {
        endpoints.push(o.x);
        status.push(o.status.to_string());
        residual.push(o.residual);
        iterations.push(o.iterations);
        evaluations.push(o.evaluations);
    }
    (
        fit.labels,
        fit.centers,
        endpoints,
        status,
        residual,
        iterations,
        evaluations,
    )
}

#[pyclass]
struct NativeModel {
    engine: Engine,
}

#[pymethods]
impl NativeModel {
    #[new]
    fn new(centers: PyReadonlyArray2<'_, f64>, sigma: f64, workers: usize) -> PyResult<Self> {
        let dim = centers.as_array().ncols();
        let engine = Engine::new(flatten(centers, dim)?, dim, sigma, workers)
            .map_err(PyValueError::new_err)?;
        Ok(Self { engine })
    }

    fn evaluate(
        &self,
        py: Python<'_>,
        x: PyReadonlyArray2<'_, f64>,
        gradient: bool,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>)> {
        let x = flatten(x, self.engine.dim())?;
        py.allow_threads(|| self.engine.evaluate(&x, gradient))
            .map_err(PyValueError::new_err)
    }

    fn fit(
        &self,
        py: Python<'_>,
        grad_tol: f64,
        merge_tol: f64,
        curvature_tol: f64,
        max_iter: usize,
    ) -> PyResult<RawFit> {
        let config = Config {
            grad_tol,
            merge_tol,
            curvature_tol,
            max_iter,
        };
        py.allow_threads(|| self.engine.fit(config))
            .map(raw)
            .map_err(PyValueError::new_err)
    }

    // Finalize CUDA descent outcomes using the same grouping and curvature tests.
    fn finalize_external(
        &self,
        py: Python<'_>,
        endpoints: PyReadonlyArray2<'_, f64>,
        residuals: Vec<f64>,
        statuses: Vec<String>,
        iterations: Vec<usize>,
        evaluations: Vec<usize>,
        grad_tol: f64,
        merge_tol: f64,
        curvature_tol: f64,
        max_iter: usize,
    ) -> PyResult<RawFit> {
        let dim = self.engine.dim();
        let x = flatten(endpoints, dim)?;
        let n = x.len() / dim;
        if [
            residuals.len(),
            statuses.len(),
            iterations.len(),
            evaluations.len(),
        ]
        .iter()
        .any(|&v| v != n)
        {
            return Err(PyValueError::new_err("inconsistent outcome lengths"));
        }
        let mut outcomes = Vec::with_capacity(n);
        for (i, q) in x.chunks_exact(dim).enumerate() {
            let status = match statuses[i].as_str() {
                "stationary" => "stationary",
                "stalled" => "stalled",
                "max_iter" => "max_iter",
                "nonfinite" => "nonfinite",
                _ => return Err(PyValueError::new_err("invalid outcome status")),
            };
            outcomes.push(Outcome {
                x: q.to_vec(),
                residual: residuals[i],
                status,
                iterations: iterations[i],
                evaluations: evaluations[i],
            });
        }
        let config = Config {
            grad_tol,
            merge_tol,
            curvature_tol,
            max_iter,
        };
        py.allow_threads(move || self.engine.finalize(outcomes, config))
            .map(raw)
            .map_err(PyValueError::new_err)
    }

    fn predict(
        &self,
        py: Python<'_>,
        x: PyReadonlyArray2<'_, f64>,
        known: PyReadonlyArray2<'_, f64>,
        grad_tol: f64,
        merge_tol: f64,
        curvature_tol: f64,
        max_iter: usize,
    ) -> PyResult<RawFit> {
        let x = flatten(x, self.engine.dim())?;
        let known = flatten(known, self.engine.dim())?;
        let config = Config {
            grad_tol,
            merge_tol,
            curvature_tol,
            max_iter,
        };
        py.allow_threads(|| self.engine.predict(&x, &known, config))
            .map(raw)
            .map_err(PyValueError::new_err)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeModel>()?;
    Ok(())
}
