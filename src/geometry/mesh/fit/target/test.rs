use crate::{
    geometry::{
        Coordinate, Direction,
        csg::{Cone, Cuboid, Cylinder, Ellipsoid, Sphere, Torus, ops::Difference},
        mesh::{Connectivity, Fitting, Mesh},
        oracle::{Partition, Projection, SolidOracle, SurfaceOracle, ToSurfaceOracle},
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
    units::Length,
};

struct Plane(Quantity<Length>);

impl SurfaceOracle for Plane {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        Some(Projection {
            point: Coordinate::from([point[0], point[1], self.0]),
            normal: Direction::const_from([0.0, 0.0, 1.0]),
            exact: true,
        })
    }
}

#[test]
fn a_surface_without_triangles_is_fitted_and_projected_to() -> Result<(), AssertionError> {
    let mut mesh = Mesh::from((
        vec![Connectivity::Hexahedral(
            vec![[0, 1, 2, 3, 4, 5, 6, 7]].into(),
        )],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
        .into(),
    ));
    let height = Quantity::new(1.2);
    let plane = Plane(height);
    let top = [4, 5, 6, 7];
    mesh.fit_patches(&top, &[(&plane, vec![top.to_vec()])], 50)?;
    assert!(
        top.iter()
            .all(|&node| mesh.coordinates()[node][2] > Quantity::new(1.0))
    );
    mesh.project(&plane, &top)?;
    top.iter().try_for_each(|&node| {
        Assert::default().eq_within_tols(mesh.coordinates()[node][2], &height)
    })
}

const RADIUS: f64 = 0.25;

fn ball() -> Result<Sphere, &'static str> {
    Sphere::new(Coordinate::const_from([0.0; 3]), Quantity::new(RADIUS))
}

const MINIMUM: [f64; 3] = [-0.3; 3];
const MAXIMUM: [f64; 3] = [0.3; 3];
const CELLS: [usize; 3] = [8; 3];

fn assert_on_the_ball(mesh: &Mesh<3>) -> Result<(), AssertionError> {
    mesh.exterior_faces()
        .into_iter()
        .flatten()
        .try_for_each(|node| {
            Assert::default().eq_within_tols(
                (&mesh.coordinates()[node] - &Coordinate::const_from([0.0; 3])).norm(),
                &Quantity::<Length>::new(RADIUS),
            )
        })
}

#[test]
fn hexahedra_are_snapped_to_a_ball_without_triangles() -> Result<(), AssertionError> {
    let mesh = Mesh::from_partition(
        &Partition::new(vec![ball()?]),
        &Coordinate::from(MINIMUM),
        &Coordinate::from(MAXIMUM),
        CELLS,
    )?
    .buffer_hexes(&ball()?, Fitting::Snap)?;
    assert_on_the_ball(&mesh)
}

#[test]
fn tetrahedra_are_snapped_to_a_ball_without_triangles() -> Result<(), AssertionError> {
    let mesh = Mesh::from_partition_tets(
        &Partition::new(vec![ball()?]),
        &Coordinate::from(MINIMUM),
        &Coordinate::from(MAXIMUM),
        CELLS,
    )?
    .buffer_tets(&ball()?, Fitting::Snap)?;
    assert_on_the_ball(&mesh)
}

fn ellipsoid() -> Result<Ellipsoid, &'static str> {
    Ellipsoid::new(
        Coordinate::const_from([0.0; 3]),
        [0.25, 0.18, 0.12].map(Quantity::new),
    )
}

fn torus() -> Result<Torus, &'static str> {
    Torus::new(
        Coordinate::const_from([0.0; 3]),
        Direction::const_from([0.0, 0.0, 1.0]),
        Quantity::new(0.18),
        Quantity::new(0.08),
    )
}

fn snapped<S>(solid: impl Fn() -> Result<S, &'static str>) -> Result<Mesh<3>, &'static str>
where
    S: ToSurfaceOracle + SolidOracle,
{
    Mesh::from_partition(
        &Partition::new(vec![solid()?]),
        &Coordinate::from(MINIMUM),
        &Coordinate::from(MAXIMUM),
        [12; 3],
    )?
    .buffer_hexes(&solid()?, Fitting::Snap)
}

fn assert_on(mesh: &Mesh<3>, solid: &impl SolidOracle) -> Result<(), AssertionError> {
    mesh.exterior_faces()
        .into_iter()
        .flatten()
        .try_for_each(|node| {
            Assert::default().eq_within_tols(
                solid.signed_distance(&mesh.coordinates()[node]),
                &Quantity::<Length>::default(),
            )
        })
}

#[test]
fn hexahedra_are_snapped_to_an_ellipsoid_without_triangles() -> Result<(), AssertionError> {
    assert_on(&snapped(ellipsoid)?, &ellipsoid()?)
}

#[test]
fn hexahedra_are_snapped_to_a_torus_without_triangles() -> Result<(), AssertionError> {
    assert_on(&snapped(torus)?, &torus()?)
}

fn cuboid() -> Result<Cuboid, &'static str> {
    Cuboid::new(
        Coordinate::const_from([-0.197, -0.177, -0.126]),
        Coordinate::const_from([0.223, 0.163, 0.134]),
    )
}

fn cylinder() -> Result<Cylinder, &'static str> {
    Cylinder::new(
        Coordinate::const_from([0.013, -0.007, -0.146]),
        Direction::const_from([0.0, 0.0, 1.0]),
        Quantity::new(0.17),
        Quantity::new(0.3),
    )
}

fn cone() -> Result<Cone, &'static str> {
    Cone::new(
        Coordinate::const_from([0.013, -0.007, -0.146]),
        Direction::const_from([0.0, 0.0, 1.0]),
        Quantity::new(0.2),
        Quantity::new(0.08),
        Quantity::new(0.3),
    )
}

fn bored() -> Result<Difference<Cuboid, Cylinder>, &'static str> {
    let bore = Cylinder::new(
        Coordinate::const_from([0.013, -0.007, -0.3]),
        Direction::const_from([0.0, 0.0, 1.0]),
        Quantity::new(0.08),
        Quantity::new(0.6),
    )?;
    Ok(Difference::new(cuboid()?, bore))
}

#[test]
fn hexahedra_are_snapped_to_a_cuboid_without_triangles() -> Result<(), AssertionError> {
    assert_on(&snapped(cuboid)?, &cuboid()?)
}

#[test]
fn hexahedra_are_snapped_to_a_cylinder_without_triangles() -> Result<(), AssertionError> {
    assert_on(&snapped(cylinder)?, &cylinder()?)
}

#[test]
fn hexahedra_are_snapped_to_a_frustum_without_triangles() -> Result<(), AssertionError> {
    assert_on(&snapped(cone)?, &cone()?)
}

#[test]
fn hexahedra_are_snapped_to_a_difference_without_triangles() -> Result<(), AssertionError> {
    assert_on(&snapped(bored)?, &bored()?)
}
