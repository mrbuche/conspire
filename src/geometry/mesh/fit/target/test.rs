use super::super::{SNAP_SWEEPS, SWEEPS};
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

fn buffered<S: SurfaceOracle + Sync>(
    cells: usize,
    surface: &S,
    fitting: Fitting,
) -> Result<(Mesh<3>, Vec<usize>), &'static str> {
    let mut grid = Mesh::from_partition(
        &Partition::new(vec![ball()?]),
        &Coordinate::from([-0.3; 3]),
        &Coordinate::from([0.3; 3]),
        [cells; 3],
    )?;
    grid.restrict()?;
    let count = grid.number_of_nodes();
    let (mut mesh, nodes) = grid.peel_boundary()?;
    let layer = &nodes[..mesh.number_of_nodes() - count];
    let patches = [(surface, mesh.exterior_faces())];
    match fitting {
        Fitting::Soft => mesh.fit_patches(&nodes, &patches, SWEEPS)?,
        Fitting::Snap => {
            mesh.fit_patches(&nodes, &patches, SNAP_SWEEPS)?;
            mesh.project(surface, layer)?;
            let interior: Vec<usize> = nodes
                .iter()
                .copied()
                .filter(|node| !layer.contains(node))
                .collect();
            mesh.fit_patches(&interior, &patches, SWEEPS)?;
        }
    }
    Ok((mesh, layer.to_vec()))
}

#[test]
fn a_ball_is_snapped_to_without_triangles() -> Result<(), AssertionError> {
    let (mesh, layer) = buffered(8, &ball()?, Fitting::Snap)?;
    layer.iter().try_for_each(|&node| {
        Assert::default().eq_within_tols(
            (&mesh.coordinates()[node] - &Coordinate::const_from([0.0; 3])).norm(),
            &Quantity::<Length>::new(RADIUS),
        )
    })
}
