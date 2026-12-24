use super::super::{
    Delaunay,
    carve::test::{boundary, volume},
    surface::test::{Count, torus},
    volume::test::{ball, criteria},
};
use crate::math::assert::AssertionError;
use crate::{
    geometry::{
        Coordinate,
        csg::{Sphere, ops::Union},
        mesh::{Mesh, Watertight, test::sphere},
        oracle::{Projection, SolidOracle, SurfaceOracle},
    },
    math::{Quantity, Tensor},
    units::Length,
};
use alloc::collections::{BTreeMap, BTreeSet};
use core::{array::from_fn, f64::consts::PI};

fn bounds(low: [f64; 3], high: [f64; 3]) -> [Coordinate<3>; 2] {
    [low.into(), high.into()]
}

fn surface(mesh: &Mesh<3>) -> ([usize; 3], bool) {
    let faces = boundary(mesh);
    let vertices: BTreeSet<usize> = faces.iter().flatten().copied().collect();
    let mut edges = BTreeMap::<[usize; 2], usize>::new();
    faces.iter().for_each(|&[a, b, c]| {
        [[a, b], [b, c], [c, a]].into_iter().for_each(|mut edge| {
            edge.sort_unstable();
            *edges.entry(edge).or_default() += 1
        })
    });
    (
        [vertices.len(), edges.len(), faces.len()],
        edges.values().all(|&count| count == 2),
    )
}

fn euler(mesh: &Mesh<3>) -> i64 {
    let ([vertices, edges, faces], closed) = surface(mesh);
    assert!(closed);
    vertices as i64 - edges as i64 + faces as i64
}

#[test]
fn a_ball_is_meshed_from_its_bounds_with_the_topology_of_a_ball() -> Result<(), AssertionError> {
    let wanted = criteria(0.3, 0.01, 2.0, 0.35, 50_000);
    let (mesh, report) = Delaunay::mesh(&ball()?, &bounds([-1.0; 3], [1.0; 3]), &wanted)?;
    assert_eq!((report.bad_facets, report.bad_cells), (0, 0), "{report:?}");
    assert_eq!(euler(&mesh), 2);
    let expected = 4.0 * PI / 3.0;
    assert!(((volume(&mesh) - expected) / expected).abs() < 0.03);
    Ok(())
}

#[test]
fn a_torus_is_meshed_from_its_bounds_with_the_topology_of_a_torus() -> Result<(), AssertionError> {
    let wanted = criteria(0.15, 0.01, 2.0, 0.2, 100_000);
    let (mesh, report) = Delaunay::mesh(
        &torus()?,
        &bounds([-1.35, -1.35, -0.35], [1.35, 1.35, 0.35]),
        &wanted,
    )?;
    assert_eq!((report.bad_facets, report.bad_cells), (0, 0), "{report:?}");
    assert_eq!(euler(&mesh), 0);
    let expected = 2.0 * PI.powi(2) * 0.35 * 0.35;
    assert!(((volume(&mesh) - expected) / expected).abs() < 0.03);
    Ok(())
}

#[test]
fn two_separate_balls_are_both_found() -> Result<(), AssertionError> {
    let balls = Union::new(
        Sphere::new([-1.5, 0.0, 0.0].into(), Length::meters(0.5))?,
        Sphere::new([1.5, 0.0, 0.0].into(), Length::meters(0.5))?,
    );
    let wanted = criteria(0.15, 0.005, 2.0, 0.2, 100_000);
    let (mesh, report) = Delaunay::mesh(
        &balls,
        &bounds([-2.0, -0.5, -0.5], [2.0, 0.5, 0.5]),
        &wanted,
    )?;
    assert_eq!((report.bad_facets, report.bad_cells), (0, 0), "{report:?}");
    assert_eq!(euler(&mesh), 4);
    let expected = 2.0 * 4.0 * PI / 3.0 * 0.125;
    assert!(((volume(&mesh) - expected) / expected).abs() < 0.04);
    Ok(())
}

#[test]
fn the_seed_is_the_corners_of_a_box_and_points_on_the_surface_not_near_each_other()
-> Result<(), AssertionError> {
    let ball = ball()?;
    let delaunay = Delaunay::seeded(&ball, &bounds([-1.0; 3], [1.0; 3]))?;
    let points: Vec<[f64; 3]> = (0..delaunay.points.len())
        .map(|node| from_fn(|axis| delaunay.points[node][axis].value()))
        .collect();
    assert!(points.len() > 30);
    points[..8].iter().for_each(|corner| {
        assert!(
            corner
                .iter()
                .all(|&component| (component.abs() - 2.0).abs() < 1e-12)
        )
    });
    points[8..]
        .iter()
        .for_each(|point| assert!(ball.signed_distance(&(*point).into()).value().abs() < 1e-9));
    let spacing = 2.0 / 8.0;
    points[8..].iter().enumerate().for_each(|(index, a)| {
        points[8 + index + 1..].iter().for_each(|b| {
            let distance = (0..3)
                .map(|axis| (a[axis] - b[axis]).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(distance >= 0.5 * spacing * (1.0 - 1e-9))
        })
    });
    Ok(())
}

#[test]
fn a_solid_that_is_not_in_the_bounds_gives_an_empty_mesh() -> Result<(), AssertionError> {
    let far = Sphere::new([50.0; 3].into(), Length::meters(1.0))?;
    assert_eq!(
        Delaunay::seeded(&far, &bounds([-1.0; 3], [1.0; 3]))?
            .points
            .len(),
        8
    );
    let wanted = criteria(0.3, 0.01, 2.0, 0.35, 50_000);
    let (mesh, report) = Delaunay::mesh(&far, &bounds([-1.0; 3], [1.0; 3]), &wanted)?;
    assert_eq!(report.added, 0);
    assert!(boundary(&mesh).is_empty());
    Ok(())
}

struct Counting<'a> {
    solid: &'a Watertight,
    distances: Count,
    sides: Count,
    crossings: Count,
}

impl SolidOracle for Counting<'_> {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        self.distances.add();
        self.solid.signed_distance(point)
    }
    fn inside(&self, point: &Coordinate<3>) -> bool {
        self.sides.add();
        self.solid.inside(point)
    }
    fn crossing(
        &self,
        inside: &Coordinate<3>,
        outside: &Coordinate<3>,
        resolution: Quantity<Length>,
    ) -> Coordinate<3> {
        self.crossings.add();
        self.solid.crossing(inside, outside, resolution)
    }
}

impl SurfaceOracle for Counting<'_> {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        self.solid.project(point)
    }
}

#[test]
fn a_solid_is_meshed_by_which_side_of_its_surface_points_are_on_not_how_far()
-> Result<(), AssertionError> {
    let sphere = Watertight::try_from(sphere(8, 16, 1.0))?;
    let counting = Counting {
        solid: &sphere,
        distances: Count::new(0),
        sides: Count::new(0),
        crossings: Count::new(0),
    };
    let (mesh, report) = Delaunay::mesh(
        &counting,
        &bounds([-1.0; 3], [1.0; 3]),
        &criteria(0.5, 0.05, 2.0, 0.6, 5000),
    )?;
    assert!(report.added > 0 && mesh.number_of_elements() > 100);
    assert_eq!(counting.distances.get(), 0);
    assert!(counting.sides.get() > 1000 && counting.crossings.get() > 100);
    Ok(())
}

#[test]
fn the_corners_of_the_box_that_is_seeded_are_nodes_of_no_element_and_can_be_taken_out()
-> Result<(), AssertionError> {
    let sphere = Watertight::try_from(sphere(8, 16, 1.0))?;
    let (mut mesh, _) = Delaunay::mesh(
        &sphere,
        &bounds([-1.0; 3], [1.0; 3]),
        &criteria(0.5, 0.05, 2.0, 0.6, 5000),
    )?;
    let before = mesh.number_of_nodes();
    let elements = mesh.number_of_elements();
    assert_eq!(mesh.remove_unused_nodes(), 8);
    assert_eq!(mesh.number_of_nodes(), before - 8);
    assert_eq!(mesh.number_of_elements(), elements);
    assert_eq!(mesh.remove_unused_nodes(), 0);
    Ok(())
}
