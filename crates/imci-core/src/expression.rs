use crate::Potential;
use nalgebra::{DMatrix, DVector};

// Opcodes: constant, variable, add, subtract, multiply, integer power,
// exponential, sine, cosine, logarithm.
pub type Instruction = (u8, usize, usize, f64);

#[derive(Clone, Debug)]
pub struct Expression {
    dim: usize,
    code: Vec<Instruction>,
    scale: f64,
}

struct Jet {
    value: f64,
    g: DVector<f64>,
    h: Option<DMatrix<f64>>,
}

impl Expression {
    pub fn new(dim: usize, code: Vec<Instruction>, scale: f64) -> Result<Self, String> {
        if !(1..=16).contains(&dim)
            || code.is_empty()
            || code.len() > 1024
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err("invalid expression dimensions, length or scale".into());
        }
        for (i, &(op, a, b, v)) in code.iter().enumerate() {
            let valid = match op {
                0 => v.is_finite(),
                1 => a < dim,
                2..=4 => a < i && b < i,
                5 => a < i && v.is_finite() && v.fract() == 0.0 && (-32.0..=32.0).contains(&v),
                6..=9 => a < i,
                _ => false,
            };
            if !valid {
                return Err("invalid expression instruction".into());
            }
        }
        Ok(Self { dim, code, scale })
    }

    fn eval(&self, x: &[f64], second: bool) -> Jet {
        assert_eq!(x.len(), self.dim);
        let n = self.dim;
        let mut jets: Vec<Jet> = Vec::with_capacity(self.code.len());
        for &(op, a, b, v) in &self.code {
            let j = match op {
                0 | 1 => {
                    let mut g = DVector::zeros(n);
                    let value = if op == 0 {
                        v
                    } else {
                        g[a] = 1.0;
                        x[a]
                    };
                    Jet {
                        value,
                        g,
                        h: second.then(|| DMatrix::zeros(n, n)),
                    }
                }
                2 | 3 => {
                    let (u, w) = (&jets[a], &jets[b]);
                    let sign = if op == 2 { 1.0 } else { -1.0 };
                    Jet {
                        value: u.value + sign * w.value,
                        g: &u.g + sign * &w.g,
                        h: second.then(|| u.h.as_ref().unwrap() + sign * w.h.as_ref().unwrap()),
                    }
                }
                4 => {
                    let (u, w) = (&jets[a], &jets[b]);
                    Jet {
                        value: u.value * w.value,
                        g: w.value * &u.g + u.value * &w.g,
                        h: second.then(|| {
                            w.value * u.h.as_ref().unwrap()
                                + u.value * w.h.as_ref().unwrap()
                                + &u.g * w.g.transpose()
                                + &w.g * u.g.transpose()
                        }),
                    }
                }
                _ => {
                    let u = &jets[a];
                    let t = u.value;
                    let (value, first, curvature) = match op {
                        5 => {
                            let k = v as i32;
                            match k {
                                0 => (1.0, 0.0, 0.0),
                                1 => (t, 1.0, 0.0),
                                2 => (t * t, 2.0 * t, 2.0),
                                _ => (t.powi(k), v * t.powi(k - 1), v * (v - 1.0) * t.powi(k - 2)),
                            }
                        }
                        6 => {
                            let e = t.exp();
                            (e, e, e)
                        }
                        7 => (t.sin(), t.cos(), -t.sin()),
                        8 => (t.cos(), -t.sin(), -t.cos()),
                        9 => (t.ln(), 1.0 / t, -1.0 / (t * t)),
                        _ => unreachable!(),
                    };
                    Jet {
                        value,
                        g: first * &u.g,
                        h: second.then(|| {
                            first * u.h.as_ref().unwrap() + curvature * (&u.g * u.g.transpose())
                        }),
                    }
                }
            };
            // Reject invalid intermediate values even if a later operation masks them.
            if !j.value.is_finite()
                || !j.g.iter().all(|v| v.is_finite())
                || j.h
                    .as_ref()
                    .map_or(false, |h| !h.iter().all(|v| v.is_finite()))
            {
                return Jet {
                    value: f64::NAN,
                    g: DVector::from_element(n, f64::NAN),
                    h: second.then(|| DMatrix::from_element(n, n, f64::NAN)),
                };
            }
            jets.push(j);
        }
        let mut j = jets.pop().unwrap();
        j.value /= self.scale;
        j.g /= self.scale;
        if let Some(h) = &mut j.h {
            *h /= self.scale;
        }
        j
    }
}

impl Potential for Expression {
    fn dim(&self) -> usize {
        self.dim
    }
    fn gradient(&self, x: &[f64]) -> DVector<f64> {
        self.eval(x, false).g
    }
    fn evaluate(&self, x: &[f64]) -> (f64, DVector<f64>, DMatrix<f64>) {
        let j = self.eval(x, true);
        (j.value, j.g, j.h.unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_derivatives() {
        let p = Expression::new(
            2,
            vec![(1, 0, 0, 0.), (1, 1, 0, 0.), (4, 0, 1, 0.), (6, 2, 0, 0.)],
            2.,
        )
        .unwrap();
        let (f, g, h) = p.evaluate(&[0., 3.]);
        assert_eq!(f, 0.5);
        assert_eq!(g.as_slice(), &[1.5, 0.]);
        assert_eq!(h[(0, 0)], 4.5);
        assert_eq!(h[(0, 1)], 0.5);
        assert_eq!(h[(1, 0)], 0.5);
        assert_eq!(h[(1, 1)], 0.0);
        assert_eq!(p.gradient(&[0., 3.]), g);
    }
    #[test]
    fn invalid_program_and_domain() {
        assert!(Expression::new(1, vec![(2, 0, 0, 0.)], 1.).is_err());
        let p = Expression::new(1, vec![(1, 0, 0, 0.), (9, 0, 0, 0.)], 1.).unwrap();
        assert!(p.gradient(&[-1.])[0].is_nan());
    }
}
