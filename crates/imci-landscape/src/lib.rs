//! Parallel multistart searches for zeros of a potential gradient.
//! Heuristic discovery, not certified enumeration.
#[cfg(test)]
use imci_core::Polynomial;
use imci_core::Potential;
use nalgebra::{DVector, SymmetricEigen};
use rayon::prelude::*;
mod trust_region;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Newton,
    Dogleg,
    Regularized,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub method: Method,
    pub grad_tol: f64,
    pub x_tol: Option<f64>,
    pub eig_atol: f64,
    pub eig_rtol: f64,
    pub max_iter: usize,
    pub workers: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            method: Method::Newton,
            grad_tol: 1e-10,
            x_tol: None,
            eig_atol: 1e-7,
            eig_rtol: 1e-10,
            max_iter: 100,
            workers: 0,
        }
    }
}
#[derive(Clone, Debug)]
pub struct Point {
    pub x: Vec<f64>,
    pub value: f64,
    pub residual: f64,
    pub eigenvalues: Vec<f64>,
    pub kind: &'static str,
    pub iterations: usize,
}
#[derive(Clone, Debug)]
pub struct Outcome {
    pub point: Option<Point>,
    pub status: &'static str,
}
fn finite(v: impl Iterator<Item = f64>) -> bool {
    v.into_iter().all(f64::is_finite)
}
fn failure(status: &'static str) -> Outcome {
    Outcome {
        point: None,
        status,
    }
}

pub fn solve(p: &impl Potential, start: &[f64], c: Config) -> Outcome {
    let mut x = DVector::from_column_slice(start);
    let mut radius = 1.0_f64;
    for iteration in 0..=c.max_iter {
        let (f, g, h) = p.evaluate(x.as_slice());
        if !f.is_finite() || !finite(g.iter().copied()) || !finite(h.iter().copied()) {
            return failure("nonfinite");
        }
        let residual = g.norm();
        if !residual.is_finite() {
            return failure("nonfinite");
        }
        let mut correction = None;
        let mut spatial_ok = true;
        if residual <= c.grad_tol {
            if let Some(tol) = c.x_tol {
                // The undamped Newton correction, not the accepted line-search
                // step, estimates local position error for a regular root.
                let Some(step) = h.clone().lu().solve(&(-&g)) else {
                    return failure("uncertain_convergence");
                };
                let size = step.iter().fold(0.0_f64, |a, b| a.hypot(*b));
                if !size.is_finite() || !finite(step.iter().copied()) {
                    return failure("uncertain_convergence");
                }
                spatial_ok = size <= tol;
                correction = Some(step);
            }
        }
        if residual <= c.grad_tol && spatial_ok {
            let Some(eig) = SymmetricEigen::try_new(h, f64::EPSILON, 1000) else {
                return failure("eigen_failure");
            };
            let mut eigenvalues: Vec<f64> = eig.eigenvalues.iter().copied().collect();
            if !finite(eigenvalues.iter().copied()) {
                return failure("eigen_failure");
            }
            eigenvalues.sort_by(f64::total_cmp);
            let cutoff =
                c.eig_atol + c.eig_rtol * eigenvalues.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
            let pos = eigenvalues.iter().filter(|&&v| v > cutoff).count();
            let neg = eigenvalues.iter().filter(|&&v| v < -cutoff).count();
            let kind = if pos + neg != p.dim() {
                "degenerate"
            } else if neg == 0 {
                "minimum"
            } else if pos == 0 {
                "maximum"
            } else {
                "saddle"
            };
            return Outcome {
                status: "converged",
                point: Some(Point {
                    x: x.as_slice().to_vec(),
                    value: f,
                    residual,
                    eigenvalues,
                    kind,
                    iterations: iteration,
                }),
            };
        }
        if iteration == c.max_iter {
            return failure(if spatial_ok {
                "max_iter"
            } else {
                "spatial_tolerance_failure"
            });
        }
        if c.method != Method::Newton {
            let step = match c.method {
                Method::Dogleg => trust_region::dogleg(&h, &g, radius),
                Method::Regularized => trust_region::regularized(&h, &g, radius),
                Method::Newton => unreachable!(),
            };
            let Some(step) = step else {
                return failure(if spatial_ok {
                    "trust_region_stalled"
                } else {
                    "spatial_tolerance_failure"
                });
            };
            let size = step.norm();
            if !size.is_finite() || size == 0.0 {
                return failure(if spatial_ok {
                    "trust_region_stalled"
                } else {
                    "spatial_tolerance_failure"
                });
            }
            // Scale both reductions by ||g||^2 to avoid squaring large residuals.
            let model_ratio = (&g + &h * &step).norm() / residual;
            let predicted = (1.0 - model_ratio) * (1.0 + model_ratio);
            let trial = &x + &step;
            let trial_ratio = if finite(trial.iter().copied()) {
                p.gradient(trial.as_slice()).norm() / residual
            } else {
                f64::INFINITY
            };
            let actual = (1.0 - trial_ratio) * (1.0 + trial_ratio);
            let rho = if predicted > 0.0 && actual.is_finite() {
                actual / predicted
            } else {
                f64::NEG_INFINITY
            };
            if rho < 0.25 {
                radius *= 0.25;
            } else if rho > 0.75 && size >= 0.9 * radius {
                radius = (2.0 * radius).min(100.0);
            }
            if rho > 1e-4 && trial_ratio < 1.0 {
                x = trial;
            } else if radius <= f64::EPSILON * x.norm().max(1.0) {
                return failure(if spatial_ok {
                    "trust_region_stalled"
                } else {
                    "spatial_tolerance_failure"
                });
            }
            continue;
        }
        // Newton on grad(f)=0. Globalize using squared gradient norm, not f.
        // If Hessian is singular or direction fails, try steepest descent on the merit function.
        let rhs = -&g;
        let merit_grad = &h * &g;
        let newton = correction.or_else(|| h.lu().solve(&rhs));
        let fallback = -merit_grad;
        let mut accepted = false;
        for direction in newton.into_iter().chain(std::iter::once(fallback)) {
            if !finite(direction.iter().copied()) || direction.norm() == 0.0 {
                continue;
            }
            let mut alpha = 1.0;
            for _ in 0..30 {
                let trial = &x + alpha * &direction;
                if finite(trial.iter().copied()) {
                    let tg = p.gradient(trial.as_slice());
                    let r = tg.norm();
                    if r.is_finite() && r < residual {
                        x = trial;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if accepted {
                break;
            }
        }
        if !accepted {
            return failure(if spatial_ok {
                "stalled"
            } else {
                "spatial_tolerance_failure"
            });
        }
    }
    failure("max_iter")
}

pub fn discover(
    p: &impl Potential,
    starts: &[Vec<f64>],
    c: Config,
) -> Result<Vec<Outcome>, String> {
    if !(c.grad_tol.is_finite()
        && c.grad_tol > 0.0
        && c.x_tol.map_or(true, |v| v.is_finite() && v > 0.0)
        && c.eig_atol.is_finite()
        && c.eig_atol >= 0.0
        && c.eig_rtol.is_finite()
        && c.eig_rtol >= 0.0
        && c.max_iter > 0
        && c.workers <= 256)
    {
        return Err("invalid solver configuration".into());
    }
    if starts
        .iter()
        .any(|x| x.len() != p.dim() || !finite(x.iter().copied()))
    {
        return Err("invalid start points".into());
    }
    let run = || starts.par_iter().map(|x| solve(p, x, c)).collect();
    if c.workers == 0 {
        Ok(run())
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(c.workers)
            .build()
            .map_err(|e| e.to_string())?;
        Ok(pool.install(run))
    }
}

/// Unique representative and number of successful searches assigned to it.
#[derive(Clone, Debug)]
pub struct Cluster {
    pub point: Point,
    pub hits: usize,
}

#[derive(Clone, Debug)]
pub struct Aggregated {
    pub points: Vec<Cluster>,
    pub statuses: std::collections::BTreeMap<&'static str, usize>,
}

// All coordinates and residuals from solve() are finite. Treat signed zeros
// as equal, matching Python's numeric tuple ordering. Stable sort preserves
// original start order when residual and coordinates are identical.
fn coordinates_cmp(a: &[f64], b: &[f64]) -> std::cmp::Ordering {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.partial_cmp(y).unwrap())
        .find(|o| !o.is_eq())
        .unwrap_or_else(|| a.len().cmp(&b.len()))
}

/// Aggregate in residual/coordinate order, keeping the first representative
/// within the absolute Euclidean tolerance. This is intentionally greedy,
/// not transitive connected-component clustering.
fn aggregate(outcomes: Vec<Outcome>, tol: f64) -> Aggregated {
    let mut statuses = std::collections::BTreeMap::new();
    let mut candidates = Vec::new();
    for o in outcomes {
        *statuses.entry(o.status).or_insert(0) += 1;
        if let Some(p) = o.point {
            candidates.push(p);
        }
    }
    candidates.sort_by(|a, b| {
        a.residual
            .partial_cmp(&b.residual)
            .unwrap()
            .then_with(|| coordinates_cmp(&a.x, &b.x))
    });
    let mut points: Vec<Cluster> = Vec::new();
    for p in candidates {
        if let Some(q) = points.iter_mut().find(|q| {
            p.x.iter()
                .zip(&q.point.x)
                .map(|(a, b)| {
                    let d = a - b;
                    d * d
                })
                .sum::<f64>()
                .sqrt()
                <= tol
        }) {
            q.hits += 1;
        } else {
            points.push(Cluster { point: p, hits: 1 });
        }
    }
    points.sort_by(|a, b| coordinates_cmp(&a.point.x, &b.point.x));
    Aggregated { points, statuses }
}

/// Native end-to-end search with aggregation before crossing into Python.
pub fn discover_aggregated(
    p: &impl Potential,
    starts: &[Vec<f64>],
    c: Config,
    dedup_tol: f64,
) -> Result<Aggregated, String> {
    if !dedup_tol.is_finite() || dedup_tol <= 0.0 {
        return Err("invalid dedup_tol".into());
    }
    Ok(aggregate(discover(p, starts, c)?, dedup_tol))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn candidate(x: f64, residual: f64, iterations: usize) -> Outcome {
        Outcome {
            status: "converged",
            point: Some(Point {
                x: vec![x],
                value: x,
                residual,
                eigenvalues: vec![1.0],
                kind: "minimum",
                iterations,
            }),
        }
    }
    #[test]
    fn greedy_aggregation() {
        // B is close to A and C, but A and C are not close. Keep A, C.
        let r = aggregate(
            vec![
                candidate(1.5, 0.2, 1),
                candidate(0.75, 0.1, 2),
                candidate(0.0, 0.0, 3),
                failure("stalled"),
            ],
            1.0,
        );
        assert_eq!(r.points.len(), 2);
        assert_eq!(r.points[0].point.x, vec![0.0]);
        assert_eq!(r.points[0].hits, 2);
        assert_eq!(r.points[1].point.x, vec![1.5]);
        assert_eq!(r.points[1].hits, 1);
        assert_eq!(r.statuses["converged"], 3);
        assert_eq!(r.statuses["stalled"], 1);
    }
    #[test]
    fn stable_ties_and_empty() {
        let r = aggregate(vec![candidate(0.0, 0.0, 9), candidate(-0.0, 0.0, 2)], 1e-5);
        assert_eq!(r.points[0].point.iterations, 9);
        assert_eq!(r.points[0].hits, 2);
        let r = aggregate(vec![], 1e-5);
        assert!(r.points.is_empty() && r.statuses.is_empty());
    }
    #[test]
    fn double_well() {
        let p = Polynomial::new(
            2,
            vec![(1., vec![4, 0]), (-2., vec![2, 0]), (1., vec![0, 2])],
        )
        .unwrap();
        let starts = vec![vec![-1.2, 0.5], vec![0., 0.], vec![1.2, 0.5]];
        let r = discover(&p, &starts, Config::default()).unwrap();
        let kinds: Vec<_> = r.iter().map(|o| o.point.as_ref().unwrap().kind).collect();
        assert_eq!(kinds, vec!["minimum", "saddle", "minimum"]);
    }
}
