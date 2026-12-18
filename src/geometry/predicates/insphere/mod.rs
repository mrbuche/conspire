#[cfg(test)]
mod test;

mod perturbed;

use super::{
    arithmetic::{Arithmetic, Estimate, Unrounded},
    at_most_two,
    expansion::Expansion,
};
use crate::geometry::Coordinate;
use core::{array::from_fn, cmp::Ordering};

pub use perturbed::insphere_perturbed;
pub(super) use perturbed::tie;

/// The sign of the in-sphere determinant of `a`, `b`, `c`, `d` and `e`, exactly.[^1]
///
/// With [`orient3d`](super::orient3d) of `a`, `b`, `c` and `d` positive, this is positive when `e`
/// is inside the sphere through them, negative when outside, and zero when on it. With them
/// negatively oriented the sign is reversed. Overflow and underflow of the intermediate products
/// are not handled.
///
/// [^1]: J. R. Shewchuk, [Discrete Comput. Geom. **18**, 305 (1997)](https://doi.org/10.1007/PL00009321).
pub fn insphere(
    a: &Coordinate<3>,
    b: &Coordinate<3>,
    c: &Coordinate<3>,
    d: &Coordinate<3>,
    e: &Coordinate<3>,
) -> Ordering {
    let points = [a, b, c, d, e].map(|point| from_fn(|axis| point[axis].value()));
    filtered(points).unwrap_or_else(|| exact(points))
}

/// The sign from floating point when it is certain, and `None` when rounding could change it.
fn filtered(points: [[f64; 3]; 5]) -> Option<Ordering> {
    value::<Estimate>(points).certain_sign()
}

/// The sign, exactly: zero for corners of a box, from floating point if nothing rounds, and from
/// expansions otherwise.
fn exact(points: [[f64; 3]; 5]) -> Ordering {
    if (0..3).all(|axis| at_most_two(points.iter().map(|point| point[axis]))) {
        return Ordering::Equal;
    }
    value::<Unrounded>(points)
        .certain_sign()
        .unwrap_or_else(|| value::<Expansion>(points).sign())
}

/// The determinant in any arithmetic: exactly as an expansion, or as an estimate with its error.
///
/// The rows are the first four points from the fifth, `e`, each with its squared length. It is
/// expanded along the lengths, and the minors share their products of `x` and `y`.
fn value<A: Arithmetic>([a, b, c, d, e]: [[f64; 3]; 5]) -> A {
    determinant([a, b, c, d].map(|point| from_fn(|axis| A::difference(point[axis], e[axis]))))
}

/// The determinant of four points measured from a fifth.
pub(super) fn determinant<A: Arithmetic>(
    [[ax, ay, az], [bx, by, bz], [cx, cy, cz], [dx, dy, dz]]: [[A; 3]; 4],
) -> A {
    let cross = |px: &A, py: &A, qx: &A, qy: &A| px.times(qy).minus(qx.times(py)).compact();
    let ab = cross(&ax, &ay, &bx, &by);
    let bc = cross(&bx, &by, &cx, &cy);
    let cd = cross(&cx, &cy, &dx, &dy);
    let da = cross(&dx, &dy, &ax, &ay);
    let ac = cross(&ax, &ay, &cx, &cy);
    let bd = cross(&bx, &by, &dx, &dy);
    let abc = az
        .times(&bc)
        .minus(bz.times(&ac))
        .sum(cz.times(&ab))
        .compact();
    let bcd = bz
        .times(&cd)
        .minus(cz.times(&bd))
        .sum(dz.times(&bc))
        .compact();
    let cda = cz
        .times(&da)
        .sum(dz.times(&ac))
        .sum(az.times(&cd))
        .compact();
    let dab = dz
        .times(&ab)
        .sum(az.times(&bd))
        .sum(bz.times(&da))
        .compact();
    let lift = |x: &A, y: &A, z: &A| x.times(x).sum(y.times(y)).sum(z.times(z)).compact();
    let from_a = lift(&ax, &ay, &az).times(&bcd).compact();
    let from_b = lift(&bx, &by, &bz).times(&cda).compact();
    let from_c = lift(&cx, &cy, &cz).times(&dab).compact();
    let from_d = lift(&dx, &dy, &dz).times(&abc).compact();
    from_d
        .minus(from_c)
        .sum(from_b.minus(from_a).compact())
        .compact()
}
