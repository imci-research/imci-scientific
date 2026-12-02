//! Gradient-flow clustering for Gaussian quantum potentials.
use imci_core::gaussian::{Gaussian, Scratch};
use nalgebra::SymmetricEigen;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub grad_tol: f64,
    pub merge_tol: f64,
    pub curvature_tol: f64,
    pub max_iter: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            grad_tol: 1e-6,
            merge_tol: 1e-2,
            curvature_tol: 1e-7,
            max_iter: 500,
        }
    }
}

impl Config {
    fn validate(self) -> Result<(), String> {
        if [self.grad_tol, self.merge_tol, self.curvature_tol]
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
            && self.max_iter > 0
        {
            Ok(())
        } else {
            Err("invalid clustering configuration".into())
        }
    }
}

#[derive(Clone, Debug)]
pub struct Outcome {
    pub x: Vec<f64>,
    pub residual: f64,
    pub iterations: usize,
    pub evaluations: usize,
    pub status: &'static str,
}

pub struct Fit {
    pub labels: Vec<i64>,
    pub centers: Vec<Vec<f64>>,
    pub outcomes: Vec<Outcome>,
}

struct Descent {
    s: Scratch,
    g: Vec<f64>,
    trial: Vec<f64>,
}

impl Descent {
    fn new(p: &Gaussian) -> Self {
        Self {
            s: p.scratch(),
            g: vec![0.0; p.dim()],
            trial: vec![0.0; p.dim()],
        }
    }

    fn solve(&mut self, p: &Gaussian, start: &[f64], c: Config) -> Outcome {
        let mut x = start.to_vec();
        let mut step = 1.0_f64;
        let mut evaluations = 0;
        for iteration in 0..=c.max_iter {
            evaluations += 1;
            let Some(v) = p.value_gradient(&x, &mut self.s, &mut self.g) else {
                return Outcome {
                    x,
                    residual: f64::NAN,
                    iterations: iteration,
                    evaluations,
                    status: "nonfinite",
                };
            };
            let residual = self.g.iter().fold(0.0_f64, |a, b| a.hypot(*b));
            let finish = |status| Outcome {
                x: x.clone(),
                residual,
                iterations: iteration,
                evaluations,
                status,
            };
            if !residual.is_finite() {
                return finish("nonfinite");
            }
            if residual <= c.grad_tol {
                return finish("stationary");
            }
            if iteration == c.max_iter {
                return finish("max_iter");
            }
            let norm2 = residual * residual;
            if !norm2.is_finite() {
                return finish("nonfinite");
            }
            let mut accepted = false;
            // Armijo descent in dimensionless coordinates. The merit function
            // is V itself, not the norm of its gradient.
            for _ in 0..40 {
                for j in 0..p.dim() {
                    self.trial[j] = x[j] - (step * self.g[j]) * p.sigma();
                }
                if self.trial != x {
                    evaluations += 1;
                    if let Some(tv) = p.value(&self.trial, &mut self.s) {
                        if tv <= v - 1e-4 * step * norm2 && tv <= v {
                            std::mem::swap(&mut x, &mut self.trial);
                            step = (step * 1.5).min(16.0);
                            accepted = true;
                            break;
                        }
                    }
                }
                step *= 0.5;
            }
            if !accepted {
                return Outcome {
                    x,
                    residual,
                    iterations: iteration,
                    evaluations,
                    status: "stalled",
                };
            }
        }
        unreachable!()
    }
}

// A reusable pool belongs to the fitted model, not to an evaluation or iteration.
// A worker count of zero uses Rayon's shared global pool.
pub struct Engine {
    potential: Gaussian,
    workers: usize,
    pool: Option<rayon::ThreadPool>,
}

impl Engine {
    pub fn new(centers: Vec<f64>, dim: usize, sigma: f64, workers: usize) -> Result<Self, String> {
        if workers > 256 {
            return Err("workers must be between 0 and 256".into());
        }
        let potential = Gaussian::new(centers, dim, sigma)?;
        let pool = if workers > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        Ok(Self {
            potential,
            workers,
            pool,
        })
    }

    pub fn dim(&self) -> usize {
        self.potential.dim()
    }
    pub fn training(&self) -> &[f64] {
        self.potential.centers()
    }
    fn check(&self, x: &[f64]) -> Result<(), String> {
        if x.len() % self.dim() != 0 || !x.iter().all(|v| v.is_finite()) {
            Err("invalid queries".into())
        } else {
            Ok(())
        }
    }
    fn map<T: Send>(&self, x: &[f64], run: impl Fn(&[f64]) -> Vec<T> + Sync + Send) -> Vec<T> {
        let n = x.len() / self.dim();
        let workers = if self.workers == 0 {
            rayon::current_num_threads()
        } else {
            self.workers
        };
        // Avoid dispatch for small query sets; chunks amortize scratch allocation.
        if workers <= 1 || n <= 1 || n.saturating_mul(self.training().len()) < 16_384 {
            return run(x);
        }
        let block = n.div_ceil(workers.saturating_mul(4)).max(1) * self.dim();
        let work = || {
            x.par_chunks(block)
                .map(&run)
                .collect::<Vec<_>>()
                .into_iter()
                .flatten()
                .collect()
        };
        if let Some(pool) = &self.pool {
            pool.install(work)
        } else {
            work()
        }
    }

    pub fn evaluate(&self, x: &[f64], gradient: bool) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.check(x)?;
        let p = &self.potential;
        let rows = self.map(x, |block| {
            let mut s = p.scratch();
            let mut g = vec![0.0; p.dim()];
            block
                .chunks_exact(p.dim())
                .map(|q| {
                    if gradient {
                        p.value_gradient(q, &mut s, &mut g)
                            .map(|v| (v, g.iter().map(|z| z / p.sigma()).collect::<Vec<_>>()))
                    } else {
                        p.value(q, &mut s).map(|v| (v, Vec::new()))
                    }
                })
                .collect()
        });
        let mut values = Vec::with_capacity(rows.len());
        let mut gradients = Vec::with_capacity(rows.len());
        for row in rows {
            let (v, g) = row.ok_or("nonfinite potential evaluation")?;
            if !g.iter().all(|z| z.is_finite()) {
                return Err("nonfinite gradient".into());
            }
            values.push(v);
            gradients.push(g);
        }
        Ok((values, gradients))
    }

    pub fn descend(&self, starts: &[f64], c: Config) -> Result<Vec<Outcome>, String> {
        c.validate()?;
        self.check(starts)?;
        let p = &self.potential;
        Ok(self.map(starts, |block| {
            let mut d = Descent::new(p);
            block
                .chunks_exact(p.dim())
                .map(|q| d.solve(p, q, c))
                .collect()
        }))
    }

    pub fn fit(&self, c: Config) -> Result<Fit, String> {
        self.finalize(self.descend(self.training(), c)?, c)
    }

    /// Group externally computed descent endpoints using the native curvature checks.
    pub fn finalize(&self, mut outcomes: Vec<Outcome>, c: Config) -> Result<Fit, String> {
        c.validate()?;
        if outcomes.len() != self.training().len() / self.dim()
            || outcomes.iter().any(|o| {
                o.x.len() != self.dim()
                    || !o.x.iter().all(|v| v.is_finite())
                    || (o.status == "stationary"
                        && (!o.residual.is_finite() || o.residual < 0.0 || o.residual > c.grad_tol))
                    || !matches!(
                        o.status,
                        "stationary" | "stalled" | "max_iter" | "nonfinite"
                    )
            })
        {
            return Err("invalid descent outcomes".into());
        }
        let components = components(&outcomes, c.merge_tol, self.potential.sigma());
        let mut centers = Vec::new();
        let mut labels = vec![-1; outcomes.len()];
        let mut s = self.potential.scratch();
        let mut g = vec![0.0; self.dim()];
        for ids in components {
            let &rep = ids
                .iter()
                .min_by(|&&i, &&j| {
                    outcomes[i]
                        .residual
                        .total_cmp(&outcomes[j].residual)
                        .then(i.cmp(&j))
                })
                .unwrap();
            let status = curvature(
                &self.potential,
                &outcomes[rep].x,
                &mut s,
                &mut g,
                c.curvature_tol,
            );
            outcomes[rep].evaluations += 1;
            if status == "minimum" {
                let label = centers.len() as i64;
                centers.push(outcomes[rep].x.clone());
                for &i in &ids {
                    labels[i] = label;
                }
            }
            for i in ids {
                outcomes[i].status = if status == "minimum" {
                    "assigned"
                } else {
                    status
                };
            }
        }
        Ok(Fit {
            labels,
            centers,
            outcomes,
        })
    }

    pub fn predict(&self, starts: &[f64], known: &[f64], c: Config) -> Result<Fit, String> {
        self.check(known)?;
        let mut outcomes = self.descend(starts, c)?;
        let mut labels = vec![-1; outcomes.len()];
        let mut s = self.potential.scratch();
        let mut g = vec![0.0; self.dim()];
        for (i, o) in outcomes.iter_mut().enumerate() {
            if o.status != "stationary" {
                continue;
            }
            let mut matches = known
                .chunks_exact(self.dim())
                .enumerate()
                .filter(|(_, center)| within(&o.x, center, c.merge_tol, self.potential.sigma()));
            match (matches.next(), matches.next()) {
                (Some((j, _)), None) => {
                    labels[i] = j as i64;
                    o.status = "matched";
                }
                (None, _) => {
                    o.evaluations += 1;
                    let status = curvature(&self.potential, &o.x, &mut s, &mut g, c.curvature_tol);
                    o.status = if status == "minimum" {
                        "unknown_minimum"
                    } else {
                        status
                    };
                }
                _ => o.status = "ambiguous",
            }
        }
        Ok(Fit {
            labels,
            centers: known.chunks_exact(self.dim()).map(|v| v.to_vec()).collect(),
            outcomes,
        })
    }
}

fn curvature(p: &Gaussian, x: &[f64], s: &mut Scratch, g: &mut [f64], tol: f64) -> &'static str {
    let Some((_, h)) = p.hessian(x, s, g) else {
        return "curvature_failure";
    };
    let Some(e) = SymmetricEigen::try_new(h, f64::EPSILON, 1000) else {
        return "curvature_failure";
    };
    if !e.eigenvalues.iter().all(|v| v.is_finite()) {
        return "curvature_failure";
    }
    let lo = e.eigenvalues.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    if lo > tol {
        "minimum"
    } else if lo < -tol {
        "nonminimum"
    } else {
        "degenerate"
    }
}

fn within(a: &[f64], b: &[f64], tol: f64, sigma: f64) -> bool {
    let mut norm = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        norm = norm.hypot((x - y) / sigma);
        if norm > tol {
            return false;
        }
    }
    norm <= tol
}

fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

// Connected components of the endpoint proximity graph. Sorting one coordinate
// avoids distant comparisons, but the worst-case cost is quadratic. In a dense
// component, skip pairs that have already been joined.
fn components(outcomes: &[Outcome], tol: f64, sigma: f64) -> Vec<Vec<usize>> {
    let mut ids: Vec<_> = (0..outcomes.len())
        .filter(|&i| outcomes[i].status == "stationary")
        .collect();
    if ids.is_empty() {
        return Vec::new();
    }
    ids.sort_by(|&i, &j| {
        outcomes[i].x[0]
            .total_cmp(&outcomes[j].x[0])
            .then(i.cmp(&j))
    });
    let mut parents: Vec<_> = (0..outcomes.len()).collect();
    for (pos, &i) in ids.iter().enumerate() {
        for &j in &ids[pos + 1..] {
            if (outcomes[j].x[0] - outcomes[i].x[0]) / sigma > tol {
                break;
            }
            let a = root(&mut parents, i);
            let b = root(&mut parents, j);
            if a != b && within(&outcomes[i].x, &outcomes[j].x, tol, sigma) {
                parents[a.max(b)] = a.min(b);
            }
        }
    }
    let mut groups = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for i in ids {
        groups.entry(root(&mut parents, i)).or_default().push(i);
    }
    groups.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn single_cluster_and_prediction() {
        let e = Engine::new(vec![2., 3., 2., 3.], 2, 1., 1).unwrap();
        let f = e.fit(Config::default()).unwrap();
        assert_eq!(f.labels, [0, 0]);
        assert_eq!(f.centers, [vec![2., 3.]]);
        let r = e.predict(&[5., 7.], &[2., 3.], Config::default()).unwrap();
        assert_eq!(r.labels, [0]);
    }
    #[test]
    fn stationary_nonminimum_rejected() {
        let p = Gaussian::new(vec![-1., 1.], 1, 1.).unwrap();
        let mut s = p.scratch();
        let mut g = [0.];
        assert_eq!(curvature(&p, &[0.], &mut s, &mut g, 1e-7), "nonminimum");
    }
    #[test]
    fn transitive_grouping() {
        let o: Vec<_> = [0., 0.75, 1.5, 5.]
            .into_iter()
            .map(|x| Outcome {
                x: vec![x],
                residual: 0.,
                iterations: 0,
                evaluations: 0,
                status: "stationary",
            })
            .collect();
        assert_eq!(components(&o, 1., 1.), [vec![0, 1, 2], vec![3]]);
    }
    #[test]
    fn serial_parallel_agree() {
        let data: Vec<_> = (0..160).map(|i| (i % 7) as f64 / 10.).collect();
        let a = Engine::new(data.clone(), 2, 1., 1).unwrap();
        let b = Engine::new(data.clone(), 2, 1., 4).unwrap();
        let x: Vec<_> = (0..400).map(|i| (i % 19) as f64 / 10.).collect();
        assert_eq!(a.evaluate(&x, true).unwrap(), b.evaluate(&x, true).unwrap());
    }
}
