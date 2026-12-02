//! Native potential evaluation and differentiation.
use nalgebra::{DMatrix, DVector};
mod expression;
pub mod gaussian;
mod quantum;
pub use expression::{Expression, Instruction};
pub use quantum::QuantumPotential;

pub trait Potential: Sync {
    fn dim(&self) -> usize;
    fn gradient(&self, x: &[f64]) -> DVector<f64>;
    fn evaluate(&self, x: &[f64]) -> (f64, DVector<f64>, DMatrix<f64>);
}

#[derive(Clone, Debug)]
pub struct Polynomial {
    dim: usize,
    terms: Vec<(f64, Vec<u32>)>,
    max_powers: [usize; 16],
}

impl Polynomial {
    pub fn new(dim: usize, terms: Vec<(f64, Vec<u32>)>) -> Result<Self, String> {
        if !(1..=16).contains(&dim) || terms.is_empty() || terms.len() > 4096 {
            return Err("dimension must be 1..=16 and term count 1..=4096".into());
        }
        if terms
            .iter()
            .any(|(c, p)| !c.is_finite() || p.len() != dim || p.iter().any(|&v| v > 32))
        {
            return Err("invalid coefficient or exponent (must be 0..=32)".into());
        }
        let mut max_powers = [0usize; 16];
        for (_, p) in &terms {
            for (i, &v) in p.iter().enumerate() {
                max_powers[i] = max_powers[i].max(v as usize);
            }
        }
        Ok(Self {
            dim,
            terms,
            max_powers,
        })
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    // Only powers used by a monomial or its derivatives are needed.
    fn powers(&self, x: &[f64]) -> [[f64; 33]; 16] {
        assert_eq!(x.len(), self.dim);
        let mut powers = [[1.0; 33]; 16];
        for (i, &xi) in x.iter().enumerate() {
            for k in 1..=self.max_powers[i] {
                powers[i][k] = powers[i][k - 1] * xi;
            }
        }
        powers
    }

    /// Gradient only; used in line searches, where value and Hessian are not needed.
    pub fn gradient(&self, x: &[f64]) -> DVector<f64> {
        let powers = self.powers(x);
        let mut g = DVector::zeros(self.dim);
        for (c, p) in &self.terms {
            for i in 0..self.dim {
                if p[i] == 0 {
                    continue;
                }
                let mut z = *c;
                for j in 0..self.dim {
                    let k = p[j] as usize - (i == j) as usize;
                    z *= powers[j][k];
                }
                g[i] += f64::from(p[i]) * z;
            }
        }
        g
    }

    /// Value, gradient, and Hessian. Derivatives never divide by coordinates.
    pub fn evaluate(&self, x: &[f64]) -> (f64, DVector<f64>, DMatrix<f64>) {
        assert_eq!(x.len(), self.dim);
        let n = self.dim;
        let mut f = 0.0;
        let mut g = DVector::zeros(n);
        let mut h = DMatrix::zeros(n, n);
        let powers = self.powers(x);
        for (c, p) in &self.terms {
            let product = |a: Option<usize>, b: Option<usize>| -> f64 {
                let mut z = *c;
                for i in 0..n {
                    let k = p[i] as usize - (a == Some(i)) as usize - (b == Some(i)) as usize;
                    z *= powers[i][k];
                }
                z
            };
            f += product(None, None);
            for i in 0..n {
                if p[i] == 0 {
                    continue;
                }
                g[i] += f64::from(p[i]) * product(Some(i), None);
                for j in i..n {
                    let pj = p[j] as i64 - (i == j) as i64;
                    if pj <= 0 {
                        continue;
                    }
                    let v = f64::from(p[i]) * pj as f64 * product(Some(i), Some(j));
                    h[(i, j)] += v;
                    if i != j {
                        h[(j, i)] += v;
                    }
                }
            }
        }
        (f, g, h)
    }
}

impl Potential for Polynomial {
    fn dim(&self) -> usize {
        Polynomial::dim(self)
    }
    fn gradient(&self, x: &[f64]) -> DVector<f64> {
        Polynomial::gradient(self, x)
    }
    fn evaluate(&self, x: &[f64]) -> (f64, DVector<f64>, DMatrix<f64>) {
        Polynomial::evaluate(self, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn full_power_evaluate(p0: &Polynomial, x: &[f64]) -> (f64, DVector<f64>, DMatrix<f64>) {
        assert_eq!(x.len(), p0.dim);
        let n = p0.dim;
        let mut f = 0.0;
        let mut g = DVector::zeros(n);
        let mut h = DMatrix::zeros(n, n);
        let mut powers = vec![[1.0; 33]; n];
        for (i, &xi) in x.iter().enumerate() {
            for k in 1..=32 {
                powers[i][k] = powers[i][k - 1] * xi;
            }
        }
        for (c, p) in &p0.terms {
            let product = |a: Option<usize>, b: Option<usize>| -> f64 {
                let mut z = *c;
                for i in 0..n {
                    let k = p[i] as usize - (a == Some(i)) as usize - (b == Some(i)) as usize;
                    z *= powers[i][k];
                }
                z
            };
            f += product(None, None);
            for i in 0..n {
                if p[i] == 0 {
                    continue;
                }
                g[i] += f64::from(p[i]) * product(Some(i), None);
                for j in i..n {
                    let pj = p[j] as i64 - (i == j) as i64;
                    if pj <= 0 {
                        continue;
                    }
                    let v = f64::from(p[i]) * pj as f64 * product(Some(i), Some(j));
                    h[(i, j)] += v;
                    if i != j {
                        h[(j, i)] += v;
                    }
                }
            }
        }
        (f, g, h)
    }

    #[test]
    fn gradient_and_full_evaluation_match_reference() {
        let cases = [
            Polynomial::new(1, vec![(3., vec![32]), (-2., vec![1]), (1., vec![0])]).unwrap(),
            Polynomial::new(
                3,
                vec![
                    (0.17, vec![4, 1, 2]),
                    (-2., vec![0, 3, 1]),
                    (4., vec![1, 0, 0]),
                    (1., vec![0, 0, 0]),
                ],
            )
            .unwrap(),
            Polynomial::new(16, vec![(0.125, vec![2; 16]), (-1., vec![0; 16])]).unwrap(),
        ];
        for p in &cases {
            for k in -10..=10 {
                let x: Vec<f64> = (0..p.dim())
                    .map(|i| ((k * 13 + i as i32 * 7) % 17) as f64 / 8.0)
                    .collect();
                let (f, g, h) = p.evaluate(&x);
                let (lf, lg, lh) = full_power_evaluate(p, &x);
                assert_eq!(f.to_bits(), lf.to_bits());
                for (a, b) in g.iter().zip(lg.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                for (a, b) in h.iter().zip(lh.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                for (a, b) in p.gradient(&x).iter().zip(g.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }
    #[test]
    fn derivatives_at_zero() {
        let p = Polynomial::new(
            2,
            vec![(3., vec![1, 1]), (2., vec![2, 0]), (4., vec![0, 1])],
        )
        .unwrap();
        let (f, g, h) = p.evaluate(&[0., 0.]);
        assert_eq!(f, 0.);
        assert_eq!(g.as_slice(), &[0., 4.]);
        assert_eq!(h[(0, 0)], 4.);
        assert_eq!(h[(0, 1)], 3.);
        assert_eq!(h[(1, 0)], 3.);
    }
}
