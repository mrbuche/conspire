use super::{circumsphere, radius_edge_ratio};
use crate::{
    geometry::{
        Coordinate,
        delaunay::{Delaunay, test::coordinates},
        predicates::test::Lcg,
    },
    math::assert::{Assert, AssertionError},
};
use core::array::from_fn;

#[test]
fn a_right_triangle_has_its_center_on_the_hypotenuse() -> Result<(), AssertionError> {
    let (center, radius) = circumsphere(&[[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]);
    Assert::default().eq_within_tols(
        Coordinate::from(center),
        &Coordinate::const_from([1.0, 1.0]),
    )?;
    Assert::default().eq_within_tols(radius, &2f64.sqrt())
}

#[test]
fn a_tetrahedron_with_corners_of_a_cube_has_its_center_in_the_middle() -> Result<(), AssertionError>
{
    let corners = [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let (center, radius) = circumsphere(&corners);
    Assert::default()
        .eq_within_tols(Coordinate::from(center), &Coordinate::const_from([0.5; 3]))?;
    Assert::default().eq_within_tols(radius, &(3f64.sqrt() / 2.0))?;
    Assert::default().eq_within_tols(radius_edge_ratio(&corners), &(6f64.sqrt() / 4.0))
}

#[test]
fn the_ratio_is_over_the_shortest_edge() -> Result<(), AssertionError> {
    let (_, radius) = circumsphere(&[[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]]);
    Assert::default().eq_within_tols(radius, &2.5)?;
    Assert::default().eq_within_tols(
        radius_edge_ratio(&[[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]]),
        &(2.5 / 3.0),
    )
}

#[test]
fn a_regular_triangle_has_the_smallest_ratio_and_a_flat_one_a_large_one() {
    let regular = radius_edge_ratio(&[[0.0, 0.0], [1.0, 0.0], [0.5, 3f64.sqrt() / 2.0]]);
    assert!((regular - 1.0 / 3f64.sqrt()).abs() < 1e-14);
    let flat = radius_edge_ratio(&[[0.0, 0.0], [1.0, 0.0], [0.5, 1e-3]]);
    assert!(flat > 100.0 * regular);
    let sliver = radius_edge_ratio(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 1e-3],
    ]);
    assert!(sliver > 100.0 * 6f64.sqrt() / 4.0)
}

#[test]
fn points_on_a_line_or_plane_have_no_finite_circumsphere() {
    let (_, radius) = circumsphere(&[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]);
    assert!(!radius.is_finite());
    let (_, radius) = circumsphere(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ]);
    assert!(!radius.is_finite())
}

macro_rules! delaunay {
    ($name:ident, $dimension:literal, $count:literal) => {
        #[test]
        fn $name() -> Result<(), AssertionError> {
            let mut random = Lcg(11);
            let points: Vec<[f64; $dimension]> =
                (0..$count).map(|_| from_fn(|_| random.unit())).collect();
            let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
            let mut checked = 0;
            for element in 0..delaunay.number_of_elements() {
                let ratio = delaunay.radius_edge_ratio(element);
                if ratio > 10.0 {
                    continue;
                }
                checked += 1;
                let center: Coordinate<$dimension> = delaunay.circumcenter(element);
                let distance = |node: usize| {
                    (0..$dimension)
                        .map(|axis| (points[node][axis] - center[axis].value()).powi(2))
                        .sum::<f64>()
                        .sqrt()
                };
                let nodes = delaunay.element(element);
                let radius = distance(nodes[0]);
                for &node in &nodes {
                    Assert::default().eq_within_tols(&distance(node), &radius)?;
                }
                assert!((0..points.len()).all(|node| distance(node) >= radius * (1.0 - 1e-9)));
            }
            assert!(checked > delaunay.number_of_elements() / 4);
            Ok(())
        }
    };
}

delaunay!(
    circumspheres_of_a_triangulation_hold_no_points_in_the_plane,
    2,
    400
);
delaunay!(
    circumspheres_of_a_triangulation_hold_no_points_in_space,
    3,
    400
);

#[test]
#[should_panic(expected = "there is no such element")]
fn an_element_that_is_not_there_has_no_center() {
    let delaunay = Delaunay::try_from(coordinates(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])).unwrap();
    delaunay.circumcenter(1);
}
