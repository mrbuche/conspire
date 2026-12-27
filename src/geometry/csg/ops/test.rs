use crate::{
    geometry::{
        Coordinate, Coordinates,
        oracle::{Projection, SolidOracle, SurfaceOracle},
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
    units::Length,
};
use core::cell::Cell;

pub fn grid() -> Coordinates<3> {
    let axis: Vec<f64> = (0..9)
        .map(|i| -0.43 + 0.2 * i as f64 + 0.011 * i as f64)
        .collect();
    let mut points = Vec::new();
    for &x in &axis {
        for &y in &axis {
            for &z in &axis {
                points.push([x, y, z]);
            }
        }
    }
    points.into()
}

#[derive(Default)]
pub struct Counts {
    pub exact: usize,
    pub inexact: usize,
    pub missing: usize,
}

impl Counts {
    pub fn found(&self) -> usize {
        self.exact + self.inexact
    }
}

pub fn check(
    oracle: &impl SolidOracle,
    expected: impl Fn(&Coordinate<3>) -> Quantity<Length>,
) -> Result<Counts, AssertionError> {
    let mut counts = Counts::default();
    for point in grid().iter() {
        Assert::default().eq_within_tols(oracle.signed_distance(point), &expected(point))?;
        match oracle.project(point) {
            None => counts.missing += 1,
            Some(projection) => {
                if projection.exact {
                    counts.exact += 1;
                } else {
                    counts.inexact += 1;
                }
                Assert::default().eq_within_tols(
                    oracle.signed_distance(&projection.point),
                    &Length::meters(0.0),
                )?;
                Assert::default().eq_within_tols(projection.normal.norm(), &Quantity::new(1.0))?;
                assert!(
                    (&projection.point - point).norm() + Length::meters(1e-12)
                        >= oracle.signed_distance(point).abs()
                );
            }
        }
    }
    Ok(counts)
}

pub struct Probe {
    center: Coordinate<3>,
    radius: Quantity<Length>,
    pub distances: Cell<usize>,
    pub sides: Cell<usize>,
}

impl Probe {
    pub fn new(center: [f64; 3], radius: f64) -> Self {
        Self {
            center: center.into(),
            radius: Length::meters(radius),
            distances: Cell::new(0),
            sides: Cell::new(0),
        }
    }
}

impl SolidOracle for Probe {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        self.distances.set(self.distances.get() + 1);
        (point - &self.center).norm() - self.radius
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.sides.set(self.sides.get() + 1);
        (point - &self.center).norm() < self.radius
    }
}

impl SurfaceOracle for Probe {
    fn project(&self, _: &Coordinate<3>) -> Option<Projection> {
        None
    }
}

pub fn sides_are_the_signs_of_the_distances(
    oracle: &impl SolidOracle,
    counts: impl Fn() -> (usize, usize),
) -> usize {
    let found: Vec<bool> = grid().iter().map(|point| oracle.inside(point)).collect();
    let (distances, sides) = counts();
    assert_eq!(distances, 0);
    assert!(sides > 0);
    let zero = Quantity::default();
    grid()
        .iter()
        .zip(&found)
        .for_each(|(point, &side)| assert_eq!(side, oracle.signed_distance(point) < zero));
    let inside = found.iter().filter(|&&side| side).count();
    assert!(0 < inside && inside < found.len());
    inside
}
