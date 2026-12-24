use super::SurfaceOracle;
use crate::{
    geometry::{
        Coordinate, Direction,
        mesh::{Connectivity, Mesh},
    },
    math::{
        Quantity,
        assert::{Assert, AssertionError},
    },
    units::Length,
};

struct Plane(Quantity<Length>);

impl SurfaceOracle for Plane {
    fn target(
        &self,
        centroid: &Coordinate<3>,
        _: Quantity<Length>,
    ) -> Option<(Coordinate<3>, Direction<3>)> {
        Some((
            self.project(centroid)?,
            Direction::const_from([0.0, 0.0, 1.0]),
        ))
    }
    fn project(&self, point: &Coordinate<3>) -> Option<Coordinate<3>> {
        Some(Coordinate::from([point[0], point[1], self.0]))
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
