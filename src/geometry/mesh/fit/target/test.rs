use crate::{
    geometry::{
        Coordinate, Direction,
        csg::Sphere,
        mesh::{Connectivity, Fitting, Mesh},
        oracle::{Partition, Projection, SurfaceOracle},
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
