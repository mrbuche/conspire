#[cfg(all(test, feature = "std"))]
mod test;

use crate::math::{Quantity, Scalar, SquareMatrix, SquareMatrixError, Tensor, TensorRank1, Vector};

/// The reproducing basis functions of moving least squares, evaluated at a point.
///
/// This is the moving least squares approximation,[^1] which with a polynomial basis is also
/// that of the reproducing kernel particle method.[^2]
///
/// Given the centers of the basis functions and the value of each one's weight
/// function at the point, returns the value of each basis function at the point.
/// The basis functions reproduce polynomials up to the given degree, meaning
/// the sum of each polynomial at the centers, weighted by the basis function
/// values, is the polynomial at the point. In particular, the values sum to one.
///
/// Returns [`SquareMatrixError::Singular`] where the centers with a weight do not determine a
/// polynomial of the degree, as when there are too few of them, when they lie on a line in two
/// dimensions, or when every weight is zero.
///
/// [^1]: P. Lancaster and K. Salkauskas, [Math. Comp. **37**, 141 (1981)](https://doi.org/10.1090/S0025-5718-1981-0616367-1).
/// [^2]: W. K. Liu, S. Jun, and Y. F. Zhang, [Int. J. Numer. Methods Fluids **20**, 1081 (1995)](https://doi.org/10.1002/fld.1650200824).
pub fn moving_least_squares<const D: usize, I, U>(
    point: &TensorRank1<D, I, U>,
    centers: &[TensorRank1<D, I, U>],
    weights: &Vector,
    degree: usize,
) -> Result<Vector, SquareMatrixError> {
    assert_eq!(centers.len(), weights.len(), "Each center needs a weight.");
    let top = weights.iter().copied().fold(0.0, Scalar::max);
    if top <= 0.0 {
        return Err(SquareMatrixError::Singular);
    }
    let offsets: Vec<TensorRank1<D, I, U>> = centers.iter().map(|center| center - point).collect();
    let largest = offsets
        .iter()
        .map(|offset| offset.norm().value())
        .fold(0.0, Scalar::max);
    let scale = Quantity::<U>::new(if largest > 0.0 { largest } else { 1.0 });
    let exponents = exponents::<D>(degree);
    let q = exponents.len();
    let basis: Vec<Vector> = offsets
        .iter()
        .map(|offset| {
            let scaled: TensorRank1<D, I> = offset.iter().map(|x| x.ratio(scale)).collect();
            monomials(&exponents, &scaled)
        })
        .collect();
    let mut moment = SquareMatrix::zero(q);
    basis.iter().zip(weights).for_each(|(g, &w)| {
        moment.iter_mut().zip(g).for_each(|(row, &g_r)| {
            row.iter_mut()
                .zip(g)
                .for_each(|(entry, &g_c)| *entry += w / top * g_r * g_c)
        })
    });
    let mut first = Vector::zero(q);
    first[0] = 1.0;
    let coefficients = moment.solve_lu(&first)?;
    Ok(basis
        .into_iter()
        .zip(weights)
        .map(|(g, &w)| {
            w / top
                * coefficients
                    .iter()
                    .zip(g)
                    .map(|(a, g_r)| a * g_r)
                    .sum::<Scalar>()
        })
        .collect())
}

/// The quartic weight function of a distance from the center, which is one at the center and
/// vanishes smoothly at and beyond the support radius.
pub fn quartic_weight<U>(distance: Quantity<U>, radius: Quantity<U>) -> Scalar {
    let normalized = distance.ratio(radius).value();
    if normalized >= 1.0 {
        0.0
    } else {
        (1.0 - normalized * normalized).powi(2)
    }
}

fn extend<const D: usize>(
    axis: usize,
    degree: usize,
    current: [usize; D],
    out: &mut Vec<[usize; D]>,
) {
    if axis == D {
        out.push(current);
        return;
    }
    let used: usize = current.iter().sum();
    for power in 0..=degree - used {
        let mut next = current;
        next[axis] = power;
        extend(axis + 1, degree, next, out);
    }
}

fn exponents<const D: usize>(degree: usize) -> Vec<[usize; D]> {
    let mut out = Vec::new();
    extend(0, degree, [0; D], &mut out);
    out.sort_by_key(|exponent| exponent.iter().sum::<usize>());
    out
}

fn monomials<const D: usize, I>(exponents: &[[usize; D]], x: &TensorRank1<D, I>) -> Vector {
    exponents
        .iter()
        .map(|exponent| {
            exponent
                .iter()
                .zip(x)
                .map(|(&power, xk)| xk.value().powi(power as i32))
                .product()
        })
        .collect()
}
