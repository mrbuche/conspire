use super::Boundary;
use crate::{
    geometry::{
        Coordinate, Direction,
        csg::{
            Cuboid, Cylinder, Sphere,
            ops::{Difference, Intersection, Union, UnionAll},
        },
    },
    math::Quantity,
};

fn cuboid(low: [f64; 3], high: [f64; 3]) -> Result<Cuboid, &'static str> {
    Cuboid::new(Coordinate::from(low), Coordinate::from(high))
}

fn cylinder(
    base: [f64; 3],
    axis: [f64; 3],
    radius: f64,
    height: f64,
) -> Result<Cylinder, &'static str> {
    Cylinder::new(
        Coordinate::from(base),
        Direction::const_from(axis),
        Quantity::new(radius),
        Quantity::new(height),
    )
}

#[test]
fn the_wall_between_two_boxes_is_not_on_their_boundary() -> Result<(), &'static str> {
    let boundary = Boundary::new(&Union::new(
        cuboid([0.0; 3], [1.0; 3])?,
        cuboid([1.0, 0.0, 0.0], [2.0, 1.0, 1.0])?,
    ))?;
    assert_eq!(boundary.surfaces.len(), 7);
    assert!(!boundary.on_boundary(&[1.0, 0.5, 0.5].into()));
    assert!(!boundary.on_boundary(&[0.5, 0.5, 0.5].into()));
    assert!(boundary.on_boundary(&[0.0, 0.5, 0.5].into()));
    assert!(boundary.on_boundary(&[2.0, 0.5, 0.5].into()));
    assert!(boundary.on_boundary(&[1.0, 0.0, 0.5].into()));
    Ok(())
}

#[test]
fn the_mouth_of_a_flush_bore_is_not_on_the_boundary() -> Result<(), &'static str> {
    let boundary = Boundary::new(&Difference::new(
        cuboid([0.0; 3], [1.0; 3])?,
        cylinder([0.5, 0.5, 0.5], [0.0, 0.0, 1.0], 0.25, 0.5)?,
    ))?;
    assert_eq!(boundary.surfaces.len(), 8);
    assert!(!boundary.on_boundary(&[0.5, 0.5, 1.0].into()));
    assert!(!boundary.on_boundary(&[0.5, 0.5, 0.75].into()));
    assert!(boundary.on_boundary(&[0.75, 0.5, 1.0].into()));
    assert!(boundary.on_boundary(&[0.75, 0.5, 0.75].into()));
    assert!(boundary.on_boundary(&[0.5, 0.5, 0.5].into()));
    assert!(boundary.on_boundary(&[0.9, 0.5, 1.0].into()));
    Ok(())
}

#[test]
fn the_crease_of_two_bores_is_on_the_boundary() -> Result<(), &'static str> {
    let bore = |axis: usize| {
        let mut base = [0.0; 3];
        let mut direction = [0.0; 3];
        base[axis] = -0.3;
        direction[axis] = 1.0;
        cylinder(base, direction, 0.11, 0.6)
    };
    let boundary = Boundary::new(&Difference::new(
        Intersection::new(
            cuboid([-0.22; 3], [0.22; 3])?,
            Sphere::new(Coordinate::from([0.0; 3]), Quantity::new(0.29))?,
        ),
        UnionAll::new(vec![bore(0)?, bore(1)?, bore(2)?]),
    ))?;
    assert!(boundary.on_boundary(&[0.11, 0.11, 0.0].into()));
    assert!(!boundary.on_boundary(&[0.0; 3].into()));
    assert!(!boundary.on_boundary(&[0.11, 0.0, 0.0].into()));
    Ok(())
}
