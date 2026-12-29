use super::{Boundary, HalfSpaces, Surface};
use crate::{
    geometry::{
        Coordinate, Direction,
        csg::{
            Cuboid, Cylinder, Sphere,
            ops::{Difference, Intersection, Union, UnionAll},
        },
        oracle::{SolidOracle, SurfaceOracle},
    },
    math::{
        Quantity,
        assert::{Assert, AssertionError},
    },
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

fn plane(point: [f64; 3], normal: [f64; 3]) -> HalfSpaces {
    HalfSpaces::Inside(Surface::Plane {
        point: point.into(),
        normal: normal.into(),
    })
}

fn ball(radius: f64) -> HalfSpaces {
    HalfSpaces::Inside(Surface::Sphere {
        center: [0.0; 3].into(),
        radius: Quantity::new(radius),
    })
}

#[test]
fn surfaces_that_are_not_ones_are_errors() {
    [
        plane([0.0; 3], [0.0; 3]),
        plane([f64::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ball(-1.0),
        ball(0.0),
        ball(f64::INFINITY),
        HalfSpaces::Union(Vec::new()),
        plane([0.0; 3], [0.0, 0.0, 1.0]),
    ]
    .iter()
    .enumerate()
    .for_each(|(index, solid)| assert!(Boundary::new(solid).is_err(), "{index}"));
}

#[test]
fn a_normal_need_not_be_of_unit_length() -> Result<(), AssertionError> {
    let boundary = Boundary::new(&{
        HalfSpaces::Intersection(
            (0..3)
                .flat_map(|axis| {
                    [-1.0, 1.0].into_iter().map(move |sign| {
                        let mut point = [0.0; 3];
                        let mut normal = [0.0; 3];
                        point[axis] = sign;
                        normal[axis] = 2.0 * sign;
                        plane(point, normal)
                    })
                })
                .collect(),
        )
    })?;
    let found = boundary
        .project(&[3.0, 0.2, 0.1].into())
        .ok_or("no point")?;
    Assert::default().eq_within_tols(&found.point, &[1.0, 0.2, 0.1].into())
}

#[test]
fn a_boundary_curves_as_the_surface_at_the_point_does() -> Result<(), &'static str> {
    let boundary = Boundary::new(&Difference::new(
        Cuboid::new([-1.0; 3].into(), [1.0; 3].into())?,
        Sphere::new([1.0, 0.0, 0.0].into(), Quantity::new(0.25))?,
    ))?;
    [
        ([0.75, 0.0, 0.0], 4.0),
        ([-1.0, 0.3, 0.2], 0.0),
        ([1.0, 0.25, 0.0], 4.0),
        ([0.7, 0.01, 0.0], 4.0),
    ]
    .into_iter()
    .try_for_each(|(point, expected)| {
        let found = boundary.curvature(&point.into()).ok_or("no curvature")?;
        assert!((found.value() - expected).abs() < 1.0e-9, "{found:?}");
        Ok(())
    })
}

#[test]
fn a_surface_that_touches_a_face_from_within_does_not_curve_it() -> Result<(), &'static str> {
    let block = || Cuboid::new([-1.0; 3].into(), [1.0; 3].into());
    let ball = Boundary::new(&Union::new(
        block()?,
        Sphere::new([0.0, 0.0, 0.75].into(), Quantity::new(0.25))?,
    ))?;
    let rod = Boundary::new(&Union::new(
        block()?,
        cylinder([-0.5, 0.0, 0.75], [1.0, 0.0, 0.0], 0.25, 1.0)?,
    ))?;
    [ball, rod].iter().try_for_each(|boundary| {
        let found = boundary
            .curvature(&[0.0, 0.0, 1.0].into())
            .ok_or("no curvature")?;
        assert_eq!(found.value(), 0.0);
        Ok(())
    })
}
