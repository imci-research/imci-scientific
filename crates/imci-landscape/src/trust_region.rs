use nalgebra::{DMatrix, DVector, SymmetricEigen};

fn norm(v: &DVector<f64>) -> f64 {
    v.iter().fold(0.0_f64, |a, b| a.hypot(*b))
}

pub(crate) fn dogleg(h: &DMatrix<f64>, g: &DVector<f64>, radius: f64) -> Option<DVector<f64>> {
    let newton = h.clone().lu().solve(&(-g)).filter(|p| norm(p).is_finite());
    if let Some(p) = &newton {
        if norm(p) <= radius {
            return Some(p.clone());
        }
    }
    let mg = h * g;
    let m = norm(&mg);
    if !m.is_finite() || m == 0.0 {
        return None;
    }
    let u = -mg / m;
    let hu = norm(&(h * &u));
    let length = if hu == 0.0 {
        radius
    } else {
        (m / hu / hu).min(radius)
    };
    let cauchy = length * u;
    if length >= radius {
        return Some(cauchy);
    }
    let Some(n) = newton else {
        return Some(cauchy);
    };
    // Intersect the second dogleg segment with the sphere, using a unit direction.
    let d = n - &cauchy;
    let dn = norm(&d);
    if dn == 0.0 || !dn.is_finite() {
        return Some(cauchy);
    }
    let v = d / dn;
    let b = cauchy.dot(&v);
    let gap = (radius - length) * (radius + length);
    let root = b.hypot(gap.max(0.0).sqrt());
    let t = if b > 0.0 { gap / (root + b) } else { root - b };
    Some(cauchy + t.min(dn) * v)
}

pub(crate) fn regularized(h: &DMatrix<f64>, g: &DVector<f64>, radius: f64) -> Option<DVector<f64>> {
    // Solve the linear least-squares trust-region subproblem in the Hessian eigenbasis.
    let eig = SymmetricEigen::try_new(h.clone(), f64::EPSILON, 1000)?;
    let scale = eig.eigenvalues.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    if !scale.is_finite() || scale == 0.0 {
        return None;
    }
    let cutoff = f64::EPSILON * h.nrows() as f64;
    let d = (eig.eigenvalues / scale).map(|a| if a.abs() > cutoff { a } else { 0.0 });
    let z = eig.eigenvectors.transpose() * (g / scale);
    if !z.iter().all(|v| v.is_finite()) {
        return None;
    }
    let unconstrained = DVector::from_iterator(
        d.len(),
        d.iter()
            .zip(z.iter())
            .map(|(&a, &b)| if a != 0.0 { -b / a } else { 0.0 }),
    );
    if norm(&unconstrained) <= radius {
        return Some(&eig.eigenvectors * unconstrained);
    }
    let q = d.component_mul(&z);
    let qn = norm(&q);
    if !qn.is_finite() || qn == 0.0 {
        return None;
    }
    // ||p(lambda)|| <= ||D z|| / lambda gives a feasible upper bracket.
    let mut hi = qn / radius;
    if !hi.is_finite() || hi <= 0.0 {
        return None;
    }
    let step = |lambda: f64| {
        DVector::from_iterator(
            d.len(),
            d.iter().zip(q.iter()).map(|(&a, &b)| -b / (a * a + lambda)),
        )
    };
    let mut lo = 0.0;
    let mut p = step(hi);
    if norm(&p) > radius {
        hi *= 2.0;
        if !hi.is_finite() {
            return None;
        }
        p = step(hi);
    }
    // Retain the feasible side of the bracket.
    for _ in 0..64 {
        let mid = if lo == 0.0 {
            hi * 0.5
        } else {
            lo + (hi - lo) * 0.5
        };
        if mid == lo || mid == hi {
            break;
        }
        let trial = step(mid);
        let n = norm(&trial);
        if n <= radius {
            hi = mid;
            p = trial;
        } else {
            lo = mid;
        }
        if (norm(&p) - radius).abs() <= 1e-8 * radius {
            break;
        }
    }
    if !norm(&p).is_finite() || norm(&p) > radius * (1.0 + 1e-12) {
        return None;
    }
    Some(&eig.eigenvectors * p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_step_inside_radius() {
        let h = DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, -4.0]));
        let g = DVector::from_vec(vec![2.0, 4.0]);
        for step in [dogleg(&h, &g, 2.0), regularized(&h, &g, 2.0)] {
            let p = step.unwrap();
            assert!((&g + &h * p).norm() < 1e-12);
        }
    }

    #[test]
    fn boundary_step_decreases_model() {
        let h = DMatrix::from_diagonal(&DVector::from_vec(vec![1.0, -0.01]));
        let g = DVector::from_vec(vec![1.0, 1.0]);
        for radius in [0.1, 2.0] {
            let p = dogleg(&h, &g, radius).unwrap();
            let q = regularized(&h, &g, radius).unwrap();
            assert!((norm(&p) - radius).abs() < 1e-10);
            assert!((norm(&q) - radius).abs() < 1e-7);
            assert!((&g + &h * &p).norm() < g.norm());
            assert!((&g + &h * &q).norm() <= (&g + &h * &p).norm() + 1e-9);
        }
    }

    #[test]
    fn singular_model() {
        let h = DMatrix::from_diagonal(&DVector::from_vec(vec![2.0, 0.0]));
        let g = DVector::from_vec(vec![2.0, 1.0]);
        for step in [dogleg(&h, &g, 2.0), regularized(&h, &g, 2.0)] {
            let p = step.unwrap();
            assert!((p[0] + 1.0).abs() < 1e-12);
            assert_eq!(p[1], 0.0);
        }
    }
}
