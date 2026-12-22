use super::{exponents, monomials, moving_least_squares, quartic_weight};
use crate::{
    math::{
        Quantity, Reference, SquareMatrixError, Tensor, TensorRank1, Vector,
        assert::{Assert, AssertionError},
        random::Rng,
    },
    units::Length,
};
use core::array::from_fn;

type Position<const D: usize> = TensorRank1<D, Reference, Length>;

const TOLERANCE: f64 = 1e-10;

fn within(tolerance: f64) -> Assert {
    Assert {
        abs_tol: tolerance,
        rel_tol: tolerance,
        ..Default::default()
    }
}

fn position<const D: usize>(components: [f64; D]) -> Position<D> {
    components.into()
}

fn components<const D: usize>(position: &Position<D>) -> TensorRank1<D, Reference> {
    position.iter().map(|x| Quantity::new(x.value())).collect()
}

fn cloud<const D: usize>(seed: u64, count: usize) -> (Vec<Position<D>>, Vector) {
    let mut rng = Rng::new(seed);
    let centers = (0..count)
        .map(|_| position(from_fn(|_| rng.uniform() - 0.5)))
        .collect();
    let weights = (0..count).map(|_| 0.1 + 0.9 * rng.uniform()).collect();
    (centers, weights)
}

fn reproduces<const D: usize>(degree: usize, count: usize) -> Result<(), AssertionError> {
    let (centers, weights) = cloud::<D>(1, count);
    let point = position::<D>(from_fn(|k| 0.05 * (k as f64 + 1.0)));
    let psi = moving_least_squares(&point, &centers, &weights, degree).unwrap();
    let exponents = exponents::<D>(degree);
    let target = monomials(&exponents, &components(&point));
    (0..exponents.len()).try_for_each(|m| {
        let sum: f64 = centers
            .iter()
            .zip(psi.iter())
            .map(|(center, p)| p * monomials(&exponents, &components(center))[m])
            .sum();
        within(TOLERANCE).eq_within_tols(sum, &target[m])
    })
}

#[test]
fn reproduces_polynomials_2d() -> Result<(), AssertionError> {
    reproduces::<2>(0, 6)?;
    reproduces::<2>(1, 8)?;
    reproduces::<2>(2, 14)?;
    reproduces::<2>(3, 20)
}

#[test]
fn reproduces_polynomials_3d() -> Result<(), AssertionError> {
    reproduces::<3>(1, 10)?;
    reproduces::<3>(2, 24)
}

#[test]
fn counts_monomials() {
    assert_eq!(exponents::<2>(1).len(), 3);
    assert_eq!(exponents::<2>(2).len(), 6);
    assert_eq!(exponents::<3>(1).len(), 4);
    assert_eq!(exponents::<3>(2).len(), 10);
    assert_eq!(exponents::<2>(2)[0], [0, 0]);
}

#[test]
fn degree_zero_is_normalized_weights() -> Result<(), AssertionError> {
    let (centers, weights) = cloud::<2>(2, 7);
    let psi = moving_least_squares(&position([0.0, 0.1]), &centers, &weights, 0).unwrap();
    let total: f64 = weights.iter().sum();
    psi.iter()
        .zip(weights.iter())
        .try_for_each(|(&p, w)| within(TOLERANCE).eq_within_tols(p, &(w / total)))
}

#[test]
fn zero_weight_gives_zero_basis() -> Result<(), AssertionError> {
    let (centers, mut weights) = cloud::<2>(3, 9);
    weights[4] = 0.0;
    let psi = moving_least_squares(&position([0.0, 0.0]), &centers, &weights, 1).unwrap();
    assert_eq!(psi[4], 0.0);
    within(TOLERANCE).eq_within_tols(psi.iter().sum::<f64>(), &1.0)
}

#[test]
fn invariant_to_shift_and_scale() -> Result<(), AssertionError> {
    let (centers, weights) = cloud::<2>(4, 9);
    let point = [0.02, -0.03];
    let base = moving_least_squares(&position(point), &centers, &weights, 2).unwrap();
    let (scale, shift) = (1.0e3, 5.0e5);
    let moved = |x: f64, y: f64| position([x * scale + shift, y * scale - shift]);
    let moved_centers: Vec<Position<2>> = centers
        .iter()
        .map(|c| moved(c[0].value(), c[1].value()))
        .collect();
    let moved =
        moving_least_squares(&moved(point[0], point[1]), &moved_centers, &weights, 2).unwrap();
    base.iter()
        .zip(moved.iter())
        .try_for_each(|(&a, b)| within(1e-8).eq_within_tols(a, b))
}

#[test]
fn invariant_to_weight_scale() -> Result<(), AssertionError> {
    let (centers, weights) = cloud::<2>(5, 9);
    let origin = position([0.0, 0.0]);
    let base = moving_least_squares(&origin, &centers, &weights, 1).unwrap();
    let tiny: Vector = weights.iter().map(|w| w * 1e-12).collect();
    let scaled = moving_least_squares(&origin, &centers, &tiny, 1).unwrap();
    base.iter()
        .zip(scaled.iter())
        .try_for_each(|(&a, b)| within(TOLERANCE).eq_within_tols(a, b))
}

#[test]
fn degenerate_supports_are_singular() {
    let weights = Vector::from([1.0; 4]);
    let collinear = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]].map(position);
    assert!(matches!(
        moving_least_squares(&position([0.5, 0.5]), &collinear, &weights, 1),
        Err(SquareMatrixError::Singular)
    ));
    let few = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]].map(position);
    let point = position([0.2, 0.2]);
    assert!(moving_least_squares(&point, &few, &Vector::from([1.0; 3]), 1).is_ok());
    assert!(moving_least_squares(&point, &few, &Vector::from([1.0; 3]), 2).is_err());
    assert!(matches!(
        moving_least_squares(&point, &few, &Vector::from([0.0; 3]), 1),
        Err(SquareMatrixError::Singular)
    ));
}

#[test]
#[should_panic(expected = "Each center needs a weight.")]
fn mismatched_weights() {
    let centers = [[0.0], [1.0]].map(position);
    let _ = moving_least_squares(&position([0.0]), &centers, &Vector::from([1.0]), 0);
}

#[test]
fn quartic_weight_shape() {
    let radius = Quantity::<Length>::new(2.0);
    let at = |fraction: f64| quartic_weight(radius * fraction, radius);
    assert_eq!(at(0.0), 1.0);
    assert_eq!(at(1.0), 0.0);
    assert_eq!(at(3.0), 0.0);
    assert!((at(0.5) - 0.5625).abs() < 1e-15);
    let samples: Vec<f64> = (0..=100).map(|i| at(i as f64 / 100.0)).collect();
    assert!(samples.windows(2).all(|w| w[1] <= w[0]));
    let slope = (at(1.0 - 1e-6) - at(1.0)) / 1e-6;
    assert!(slope.abs() < 1e-5, "not flat at the edge: {slope}");
}
