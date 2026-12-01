use imci_core::{Expression, Instruction, Polynomial, Potential, QuantumPotential};
use imci_landscape::{discover, discover_aggregated, Config, Method};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;

type RawOutcome = (
    String,
    Option<(Vec<f64>, f64, f64, Vec<f64>, String, usize)>,
);
type UniquePoint = (Vec<f64>, f64, f64, Vec<f64>, String, usize, usize);

fn prepare(
    coefficients: PyReadonlyArray1<'_, f64>,
    exponents: PyReadonlyArray2<'_, u32>,
    starts: PyReadonlyArray2<'_, f64>,
) -> PyResult<(Polynomial, Vec<Vec<f64>>)> {
    let exponents = exponents.as_array();
    let coefficients = coefficients.as_array();
    let starts = starts.as_array();
    if coefficients.len() != exponents.nrows() || starts.ncols() != exponents.ncols() {
        return Err(PyValueError::new_err("inconsistent shapes"));
    }
    let terms = coefficients
        .iter()
        .copied()
        .zip(exponents.rows().into_iter().map(|r| r.to_vec()))
        .collect();
    let p = Polynomial::new(exponents.ncols(), terms).map_err(PyValueError::new_err)?;
    let starts = starts.rows().into_iter().map(|r| r.to_vec()).collect();
    Ok((p, starts))
}

fn parse_method(method: &str) -> PyResult<Method> {
    match method {
        "newton" => Ok(Method::Newton),
        "dogleg" => Ok(Method::Dogleg),
        "regularized" => Ok(Method::Regularized),
        _ => Err(PyValueError::new_err("invalid method")),
    }
}

#[pyfunction]
#[pyo3(signature=(coefficients, exponents, starts, grad_tol, eig_atol, eig_rtol, max_iter, workers, x_tol=None, method="newton"))]
fn search(
    py: Python<'_>,
    coefficients: PyReadonlyArray1<'_, f64>,
    exponents: PyReadonlyArray2<'_, u32>,
    starts: PyReadonlyArray2<'_, f64>,
    grad_tol: f64,
    eig_atol: f64,
    eig_rtol: f64,
    max_iter: usize,
    workers: usize,
    x_tol: Option<f64>,
    method: &str,
) -> PyResult<Vec<RawOutcome>> {
    let (p, starts) = prepare(coefficients, exponents, starts)?;
    let config = Config {
        method: parse_method(method)?,
        grad_tol,
        x_tol,
        eig_atol,
        eig_rtol,
        max_iter,
        workers,
    };
    let results = py
        .allow_threads(move || discover(&p, &starts, config))
        .map_err(PyValueError::new_err)?;
    Ok(results
        .into_iter()
        .map(|o| {
            (
                o.status.to_string(),
                o.point.map(|p| {
                    (
                        p.x,
                        p.value,
                        p.residual,
                        p.eigenvalues,
                        p.kind.to_string(),
                        p.iterations,
                    )
                }),
            )
        })
        .collect())
}

#[pyfunction]
#[pyo3(signature=(coefficients, exponents, starts, grad_tol, eig_atol, eig_rtol, max_iter, workers, dedup_tol, x_tol=None, method="newton"))]
fn search_aggregated(
    py: Python<'_>,
    coefficients: PyReadonlyArray1<'_, f64>,
    exponents: PyReadonlyArray2<'_, u32>,
    starts: PyReadonlyArray2<'_, f64>,
    grad_tol: f64,
    eig_atol: f64,
    eig_rtol: f64,
    max_iter: usize,
    workers: usize,
    dedup_tol: f64,
    x_tol: Option<f64>,
    method: &str,
) -> PyResult<(Vec<UniquePoint>, BTreeMap<String, usize>)> {
    let (p, starts) = prepare(coefficients, exponents, starts)?;
    let config = Config {
        method: parse_method(method)?,
        grad_tol,
        x_tol,
        eig_atol,
        eig_rtol,
        max_iter,
        workers,
    };
    let result = py
        .allow_threads(move || discover_aggregated(&p, &starts, config, dedup_tol))
        .map_err(PyValueError::new_err)?;
    let points = result
        .points
        .into_iter()
        .map(|q| {
            let p = q.point;
            (
                p.x,
                p.value,
                p.residual,
                p.eigenvalues,
                p.kind.to_string(),
                p.iterations,
                q.hits,
            )
        })
        .collect();
    let statuses = result
        .statuses
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    Ok((points, statuses))
}

#[pyfunction]
fn evaluate_expression(
    dim: usize,
    code: Vec<Instruction>,
    x: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let p = Expression::new(dim, code, 1.0).map_err(PyValueError::new_err)?;
    let x = x.as_array().to_vec();
    if x.len() != dim || !x.iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err("invalid coordinates"));
    }
    let (f, g, h) = p.evaluate(&x);
    Ok((
        f,
        g.as_slice().to_vec(),
        (0..dim)
            .map(|i| (0..dim).map(|j| h[(i, j)]).collect())
            .collect(),
    ))
}

#[pyfunction]
#[pyo3(signature=(dim, code, scale, starts, grad_tol, eig_atol, eig_rtol, max_iter, workers, dedup_tol, x_tol=None, method="newton"))]
fn search_expression(
    py: Python<'_>,
    dim: usize,
    code: Vec<Instruction>,
    scale: f64,
    starts: PyReadonlyArray2<'_, f64>,
    grad_tol: f64,
    eig_atol: f64,
    eig_rtol: f64,
    max_iter: usize,
    workers: usize,
    dedup_tol: f64,
    x_tol: Option<f64>,
    method: &str,
) -> PyResult<(Vec<UniquePoint>, BTreeMap<String, usize>)> {
    let p = Expression::new(dim, code, scale).map_err(PyValueError::new_err)?;
    let starts = starts.as_array();
    if starts.ncols() != dim {
        return Err(PyValueError::new_err("inconsistent shapes"));
    }
    let starts: Vec<Vec<f64>> = starts.rows().into_iter().map(|r| r.to_vec()).collect();
    let config = Config {
        method: parse_method(method)?,
        grad_tol,
        x_tol,
        eig_atol,
        eig_rtol,
        max_iter,
        workers,
    };
    let result = py
        .allow_threads(move || discover_aggregated(&p, &starts, config, dedup_tol))
        .map_err(PyValueError::new_err)?;
    let points = result
        .points
        .into_iter()
        .map(|q| {
            let p = q.point;
            (
                p.x,
                p.value,
                p.residual,
                p.eigenvalues,
                p.kind.to_string(),
                p.iterations,
                q.hits,
            )
        })
        .collect();
    Ok((
        points,
        result
            .statuses
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    ))
}

fn prepare_quantum(centers: PyReadonlyArray2<'_, f64>, sigma: f64) -> PyResult<QuantumPotential> {
    let centers = centers.as_array();
    QuantumPotential::new(
        centers.ncols(),
        centers.rows().into_iter().map(|r| r.to_vec()).collect(),
        sigma,
    )
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn evaluate_quantum(
    centers: PyReadonlyArray2<'_, f64>,
    sigma: f64,
    x: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let p = prepare_quantum(centers, sigma)?;
    let dim = p.dim();
    let x = x.as_array().to_vec();
    if x.len() != dim || !x.iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err("invalid coordinates"));
    }
    let (f, g, h) = p.evaluate(&x);
    Ok((
        f,
        g.as_slice().to_vec(),
        (0..dim)
            .map(|i| (0..dim).map(|j| h[(i, j)]).collect())
            .collect(),
    ))
}

#[pyfunction]
#[pyo3(signature=(centers, sigma, starts, grad_tol, eig_atol, eig_rtol, max_iter, workers, dedup_tol, x_tol=None, method="newton"))]
fn search_quantum(
    py: Python<'_>,
    centers: PyReadonlyArray2<'_, f64>,
    sigma: f64,
    starts: PyReadonlyArray2<'_, f64>,
    grad_tol: f64,
    eig_atol: f64,
    eig_rtol: f64,
    max_iter: usize,
    workers: usize,
    dedup_tol: f64,
    x_tol: Option<f64>,
    method: &str,
) -> PyResult<(Vec<UniquePoint>, BTreeMap<String, usize>)> {
    let p = prepare_quantum(centers, sigma)?;
    let starts = starts.as_array();
    if starts.ncols() != p.dim() {
        return Err(PyValueError::new_err("inconsistent shapes"));
    }
    let starts: Vec<Vec<f64>> = starts.rows().into_iter().map(|r| r.to_vec()).collect();
    let config = Config {
        method: parse_method(method)?,
        grad_tol,
        x_tol,
        eig_atol,
        eig_rtol,
        max_iter,
        workers,
    };
    let result = py
        .allow_threads(move || discover_aggregated(&p, &starts, config, dedup_tol))
        .map_err(PyValueError::new_err)?;
    let points = result
        .points
        .into_iter()
        .map(|q| {
            let p = q.point;
            (
                p.x,
                p.value,
                p.residual,
                p.eigenvalues,
                p.kind.to_string(),
                p.iterations,
                q.hits,
            )
        })
        .collect();
    Ok((
        points,
        result
            .statuses
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    ))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(search, m)?)?;
    m.add_function(wrap_pyfunction!(search_aggregated, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_expression, m)?)?;
    m.add_function(wrap_pyfunction!(search_expression, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_quantum, m)?)?;
    m.add_function(wrap_pyfunction!(search_quantum, m)?)?;
    Ok(())
}
