use crate::Potential;
use nalgebra::{DMatrix, DVector};

/// Gaussian quantum potential, with the additive energy constant omitted.
#[derive(Clone, Debug)]
pub struct QuantumPotential {
    dim: usize,
    centers: Vec<Vec<f64>>,
    sigma: f64,
}

impl QuantumPotential {
    pub fn new(dim: usize, centers: Vec<Vec<f64>>, sigma: f64) -> Result<Self, String> {
        if !(1..=16).contains(&dim) || !(1..=4096).contains(&centers.len()) {
            return Err("expected 1..=4096 centers and 1..=16 dimensions".into());
        }
        if centers
            .iter()
            .any(|c| c.len() != dim || c.iter().any(|v| !v.is_finite()))
        {
            return Err("invalid centers".into());
        }
        let inv = 1.0 / sigma;
        if !sigma.is_finite() || sigma <= 0.0 || !(inv * inv).is_finite() || inv * inv == 0.0 {
            return Err("invalid bandwidth".into());
        }
        Ok(Self {
            dim,
            centers,
            sigma,
        })
    }

    fn moments(&self, x: &[f64], second: bool) -> (f64, DVector<f64>, DMatrix<f64>) {
        assert_eq!(x.len(), self.dim);
        let n = self.dim;
        let anchor = &self.centers[0];
        let t: Vec<f64> = x
            .iter()
            .zip(anchor)
            .map(|(a, b)| (a - b) / self.sigma)
            .collect();
        let mut offsets = Vec::with_capacity(self.centers.len());
        let mut differences = Vec::with_capacity(self.centers.len());
        let mut minimum = 0.0;
        let mut nearest = 0;
        // u_i - u_0 = t_0 . delta_i + ||delta_i||^2 / 2.
        for (index, c) in self.centers.iter().enumerate() {
            let mut delta = [0.0; 16];
            let mut offset = 0.0;
            for i in 0..n {
                delta[i] = (anchor[i] - c[i]) / self.sigma;
                offset += delta[i] * (t[i] + 0.5 * delta[i]);
            }
            if !offset.is_finite() {
                return (
                    f64::NAN,
                    DVector::from_element(n, f64::NAN),
                    DMatrix::from_element(n, n, f64::NAN),
                );
            }
            if offset < minimum {
                minimum = offset;
                nearest = index;
            }
            offsets.push(offset);
            differences.push(delta);
        }
        let base = x
            .iter()
            .zip(&self.centers[nearest])
            .map(|(a, b)| {
                let v = (a - b) / self.sigma;
                0.5 * v * v
            })
            .sum::<f64>();
        let weights: Vec<f64> = offsets.iter().map(|u| (minimum - u).exp()).collect();
        let total: f64 = weights.iter().sum();
        let mut mean_delta = [0.0; 16];
        let mut mean_u = 0.0;
        for ((delta, &u), &w) in differences.iter().zip(&offsets).zip(&weights) {
            if w == 0.0 {
                continue;
            }
            let w = w / total;
            mean_u += w * (u - minimum);
            for i in 0..n {
                mean_delta[i] += w * delta[i];
            }
        }
        let mut g = DVector::from_iterator(n, (0..n).map(|i| t[i] + mean_delta[i]));
        let mut h = if second {
            DMatrix::identity(n, n)
        } else {
            DMatrix::zeros(0, 0)
        };
        for ((delta, &u), &w) in differences.iter().zip(&offsets).zip(&weights) {
            if w == 0.0 {
                continue;
            }
            let w = w / total;
            let du = (u - minimum) - mean_u;
            let mut dt = [0.0; 16];
            for i in 0..n {
                dt[i] = delta[i] - mean_delta[i];
                g[i] -= w * du * dt[i];
            }
            if second {
                for i in 0..n {
                    for j in i..n {
                        let v = w * (du - 2.0) * dt[i] * dt[j];
                        h[(i, j)] += v;
                        if i != j {
                            h[(j, i)] += v;
                        }
                    }
                }
            }
        }
        let inv = 1.0 / self.sigma;
        g *= inv;
        h *= inv * inv;
        (base + mean_u, g, h)
    }
}

impl Potential for QuantumPotential {
    fn dim(&self) -> usize {
        self.dim
    }
    fn gradient(&self, x: &[f64]) -> DVector<f64> {
        self.moments(x, false).1
    }
    fn evaluate(&self, x: &[f64]) -> (f64, DVector<f64>, DMatrix<f64>) {
        self.moments(x, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_center_far_field() {
        let p = QuantumPotential::new(2, vec![vec![1., -2.]], 0.5).unwrap();
        let (f, g, h) = p.evaluate(&[1001., -2.]);
        assert_eq!(f, 2_000_000.);
        assert_eq!(g.as_slice(), &[4000., 0.]);
        assert_eq!(h, DMatrix::identity(2, 2) * 4.);
    }

    #[test]
    fn pair_at_origin() {
        let p = QuantumPotential::new(2, vec![vec![-1., 0.], vec![1., 0.]], 1.).unwrap();
        let (f, g, h) = p.evaluate(&[0., 0.]);
        assert_eq!(f, 0.5);
        assert_eq!(g.as_slice(), &[0., 0.]);
        assert_eq!(h[(0, 0)], -1.);
        assert_eq!(h[(1, 1)], 1.);
        assert_eq!(h[(0, 1)], 0.);
    }
}
