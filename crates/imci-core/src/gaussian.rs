//! Equal-weight, equal-bandwidth Gaussian quantum potential.
use nalgebra::DMatrix;

#[derive(Debug)]
pub struct Gaussian {
    centers: Vec<f64>,
    dim: usize,
    sigma: f64,
    inv: f64,
}

/// Workspace for a single query. Gradients and Hessians returned by the
/// evaluator are with respect to dimensionless coordinates x / sigma.
pub struct Scratch {
    offsets: Vec<f64>,
    weights: Vec<f64>,
    t: Vec<f64>,
    mean: Vec<f64>,
    delta: Vec<f64>,
}

impl Gaussian {
    pub fn new(centers: Vec<f64>, dim: usize, sigma: f64) -> Result<Self, String> {
        let inv = 1.0 / sigma;
        if dim == 0
            || centers.is_empty()
            || centers.len() % dim != 0
            || !centers.iter().all(|v| v.is_finite())
        {
            return Err("invalid centers".into());
        }
        if !sigma.is_finite()
            || sigma <= 0.0
            || !inv.is_finite()
            || !(inv * inv).is_finite()
            || inv * inv == 0.0
        {
            return Err("invalid bandwidth".into());
        }
        Ok(Self {
            centers,
            dim,
            sigma,
            inv,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn sigma(&self) -> f64 {
        self.sigma
    }
    pub fn centers(&self) -> &[f64] {
        &self.centers
    }

    pub fn scratch(&self) -> Scratch {
        let n = self.centers.len() / self.dim;
        Scratch {
            offsets: vec![0.0; n],
            weights: vec![0.0; n],
            t: vec![0.0; self.dim],
            mean: vec![0.0; self.dim],
            delta: vec![0.0; self.dim],
        }
    }

    // Choose a nearby anchor using direct distances, then compute relative
    // distances without subtracting squared norms. The minimum relative
    // offset, rather than the approximate nearest index, sets the exponent.
    fn prepare(&self, x: &[f64], s: &mut Scratch) -> Option<(usize, f64, f64)> {
        if x.len() != self.dim || !x.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut nearest = 0;
        let mut base = f64::INFINITY;
        for (i, c) in self.centers.chunks_exact(self.dim).enumerate() {
            let u = 0.5
                * x.iter()
                    .zip(c)
                    .map(|(&a, &b)| {
                        let t = (a - b) * self.inv;
                        t * t
                    })
                    .sum::<f64>();
            if u < base {
                nearest = i;
                base = u;
            }
        }
        if !base.is_finite() {
            return None;
        }
        let anchor = &self.centers[nearest * self.dim..(nearest + 1) * self.dim];
        for j in 0..self.dim {
            s.t[j] = (x[j] - anchor[j]) * self.inv;
        }
        let mut lo = 0.0_f64;
        for (i, c) in self.centers.chunks_exact(self.dim).enumerate() {
            let du = (0..self.dim)
                .map(|j| {
                    let delta = (anchor[j] - c[j]) * self.inv;
                    delta * (s.t[j] + 0.5 * delta)
                })
                .sum::<f64>();
            if !du.is_finite() {
                return None;
            }
            s.offsets[i] = du;
            lo = lo.min(du);
        }
        let mut total = 0.0;
        let mut mean_u = 0.0;
        for (du, w) in s.offsets.iter_mut().zip(&mut s.weights) {
            *du -= lo;
            *w = (-*du).exp();
            // Avoid 0 * infinity when a remote center has zero weight.
            if *w > 0.0 {
                total += *w;
                mean_u += *w * *du;
            }
        }
        if !total.is_finite() || total <= 0.0 || !mean_u.is_finite() {
            return None;
        }
        mean_u /= total;
        for w in &mut s.weights {
            *w /= total;
        }
        let value = (base + lo) + mean_u;
        if !value.is_finite() {
            return None;
        }
        Some((nearest, value, mean_u))
    }

    pub fn value(&self, x: &[f64], s: &mut Scratch) -> Option<f64> {
        self.prepare(x, s).map(|(_, v, _)| v)
    }

    pub fn value_gradient(&self, x: &[f64], s: &mut Scratch, g: &mut [f64]) -> Option<f64> {
        self.moments(x, s, g, None)
    }

    pub fn hessian(
        &self,
        x: &[f64],
        s: &mut Scratch,
        g: &mut [f64],
    ) -> Option<(f64, DMatrix<f64>)> {
        let mut h = DMatrix::identity(self.dim, self.dim);
        let v = self.moments(x, s, g, Some(&mut h))?;
        if !h.iter().all(|x| x.is_finite()) {
            return None;
        }
        Some((v, h))
    }

    fn moments(
        &self,
        x: &[f64],
        s: &mut Scratch,
        g: &mut [f64],
        mut h: Option<&mut DMatrix<f64>>,
    ) -> Option<f64> {
        if g.len() != self.dim {
            return None;
        }
        let (nearest, value, mean_u) = self.prepare(x, s)?;
        let anchor = &self.centers[nearest * self.dim..(nearest + 1) * self.dim];
        s.mean.fill(0.0);
        for (c, &w) in self.centers.chunks_exact(self.dim).zip(&s.weights) {
            if w == 0.0 {
                continue;
            }
            for j in 0..self.dim {
                s.mean[j] += w * ((anchor[j] - c[j]) * self.inv);
            }
        }
        for j in 0..self.dim {
            g[j] = s.t[j] + s.mean[j];
        }
        for (i, c) in self.centers.chunks_exact(self.dim).enumerate() {
            let w = s.weights[i];
            if w == 0.0 {
                continue;
            }
            let du = s.offsets[i] - mean_u;
            for j in 0..self.dim {
                s.delta[j] = (anchor[j] - c[j]) * self.inv - s.mean[j];
                g[j] -= (w * du) * s.delta[j];
            }
            if let Some(h) = h.as_deref_mut() {
                for j in 0..self.dim {
                    for k in j..self.dim {
                        let v = (w * (du - 2.0)) * s.delta[j] * s.delta[k];
                        h[(j, k)] += v;
                        if j != k {
                            h[(k, j)] += v;
                        }
                    }
                }
            }
        }
        g.iter().all(|v| v.is_finite()).then_some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_center() {
        let p = Gaussian::new(vec![1., -2.], 2, 2.).unwrap();
        let mut s = p.scratch();
        let mut g = [0.; 2];
        let (v, h) = p.hessian(&[3., 2.], &mut s, &mut g).unwrap();
        assert_eq!(v, 2.5);
        assert_eq!(g, [1., 2.]);
        assert_eq!(h, DMatrix::identity(2, 2));
    }

    #[test]
    fn matches_landscape_evaluator() {
        use crate::{Potential, QuantumPotential};
        for dim in [1, 2, 4, 8, 16] {
            let centers: Vec<Vec<f64>> = (0..19)
                .map(|i| {
                    (0..dim)
                        .map(|j| ((13 * i + 7 * j) % 31) as f64 / 10.0 - 1.5)
                        .collect()
                })
                .collect();
            for sigma in [0.25, 1.0, 4.0] {
                let a = QuantumPotential::new(dim, centers.clone(), sigma).unwrap();
                let b =
                    Gaussian::new(centers.iter().flatten().copied().collect(), dim, sigma).unwrap();
                let mut s = b.scratch();
                let mut g = vec![0.0; dim];
                for i in 0..11 {
                    let x: Vec<_> = (0..dim)
                        .map(|j| ((7 * i + 11 * j) % 23) as f64 / 8.0 - 1.5)
                        .collect();
                    let (av, ag, ah) = a.evaluate(&x);
                    let (bv, bh) = b.hessian(&x, &mut s, &mut g).unwrap();
                    let close = |x: f64, y: f64| (x - y).abs() <= 1e-10 * y.abs().max(1.0);
                    assert!(close(bv, av));
                    assert!(g.iter().zip(ag.iter()).all(|(&x, &y)| close(x / sigma, y)));
                    assert!(bh
                        .iter()
                        .zip(ah.iter())
                        .all(|(&x, &y)| close(x / (sigma * sigma), y)));
                    let v = b.value_gradient(&x, &mut s, &mut g).unwrap();
                    assert_eq!(v, bv);
                    assert_eq!(b.value(&x, &mut s).unwrap(), bv);
                }
            }
        }
    }

    #[test]
    fn far_field_pair() {
        let p = Gaussian::new(vec![-1., 0., 1., 0.], 2, 1.).unwrap();
        let mut s = p.scratch();
        let mut g = [0.; 2];
        let (_, h) = p.hessian(&[0., 1e8], &mut s, &mut g).unwrap();
        assert_eq!(g, [0., 1e8]);
        assert_eq!(h[(0, 0)], -1.);
        assert_eq!(h[(1, 1)], 1.);
    }
}
