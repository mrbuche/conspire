use super::super::{NORMALIZED_DIRECTIONS, Tessellation, watertight::Watertight};
use crate::geometry::{
    Coordinate,
    mesh::{
        Smoothing, Weighting,
        test::{CONNECTIVITY, COORDINATES, sphere},
    },
    oracle::SolidOracle,
    predicates::test::Lcg,
};
use core::array::from_fn;

fn cube() -> Tessellation {
    (CONNECTIVITY.to_vec(), COORDINATES.to_vec()).into()
}

fn ray_cast(surface: &Tessellation, point: &Coordinate<3>) -> bool {
    surface.encloses(
        point,
        surface.mesh().coordinates(),
        surface.faces(),
        surface.flat_normals(),
        &NORMALIZED_DIRECTIONS,
    )
}

fn points(random: &mut Lcg, low: f64, high: f64, number: usize) -> Vec<Coordinate<3>> {
    (0..number)
        .map(|_| from_fn(|_| low + (high - low) * random.unit()).into())
        .collect()
}

fn compare(surface: &Tessellation, points: &[Coordinate<3>]) -> (usize, usize, usize) {
    let (mut inside, mut outside, mut unanswered) = (0, 0, 0);
    points
        .iter()
        .for_each(|point| match surface.interior().locate(point) {
            Some(known) => {
                assert_eq!(known, ray_cast(surface, point), "{point:?}");
                if known { inside += 1 } else { outside += 1 }
            }
            None => unanswered += 1,
        });
    (inside, outside, unanswered)
}

#[test]
fn the_grid_answers_as_the_ray_cast_does_where_it_answers_for_a_cube_and_a_sphere() {
    let mut random = Lcg(3);
    let cube = cube();
    let (inside, outside, unanswered) = compare(&cube, &points(&mut random, -0.6, 1.6, 20_000));
    assert!(inside > 1000 && outside > 1000 && unanswered > 100);
    assert!(unanswered < inside + outside);
    let sphere = sphere(8, 16, 1.0);
    let (inside, outside, unanswered) = compare(&sphere, &points(&mut random, -1.4, 1.4, 20_000));
    assert!(inside > 1000 && outside > 1000 && unanswered > 100);
    assert!(unanswered < inside + outside);
}

#[test]
fn the_grid_does_not_answer_for_a_point_on_the_surface_or_a_face_or_an_edge_of_it() {
    [cube(), sphere(8, 16, 1.0)].iter().for_each(|surface| {
        let coordinates = surface.mesh().coordinates();
        surface.faces().iter().for_each(|face| {
            let [a, b, c] = face.map(|node| &coordinates[node]);
            [
                a.clone(),
                (a + b) * 0.5,
                (b + c) * 0.5,
                (c + a) * 0.5,
                (a + b + c) * (1.0 / 3.0),
            ]
            .iter()
            .for_each(|point| assert!(surface.interior().locate(point).is_none(), "{point:?}"))
        })
    });
}

#[test]
fn a_point_beyond_the_grid_is_outside_and_one_that_is_not_finite_is_not_answered() {
    let sphere = sphere(8, 16, 1.0);
    let interior = sphere.interior();
    assert_eq!(interior.locate(&[50.0, 0.0, 0.0].into()), Some(false));
    assert_eq!(interior.locate(&[0.0, 0.0, -1.5].into()), Some(false));
    assert_eq!(interior.locate(&[0.0, 0.0, 0.0].into()), Some(true));
    assert_eq!(interior.locate(&[f64::NAN, 0.0, 0.0].into()), None);
    assert_eq!(interior.locate(&[0.0, f64::INFINITY, 0.0].into()), None);
}

#[test]
fn a_solid_says_what_the_ray_cast_does_for_points_everywhere() {
    let mut random = Lcg(8);
    [(cube(), -0.5, 1.5), (sphere(6, 12, 1.0), -1.3, 1.3)]
        .into_iter()
        .for_each(|(surface, low, high)| {
            let points = points(&mut random, low, high, 20_000);
            let solid = Watertight::try_from(surface).unwrap();
            let inside = points
                .iter()
                .filter(|point| {
                    let known = solid.inside(point);
                    assert_eq!(known, ray_cast(&solid, point), "{point:?}");
                    known
                })
                .count();
            assert!(inside > 500 && inside < points.len() - 500);
        });
}

#[test]
fn the_grid_follows_the_surface_when_it_is_smoothed() {
    let mut surface = sphere(6, 12, 1.0);
    let before = points(&mut Lcg(5), -1.2, 1.2, 20_000);
    assert!(compare(&surface, &before).2 > 0);
    surface
        .smooth(Smoothing::Laplace {
            iterations: 6,
            scale: 0.6,
            weighting: Weighting::Uniform,
            preserve_boundary: false,
            preserve_interfaces: false,
        })
        .unwrap();
    let answered = compare(&surface, &before);
    assert!(answered.0 > 100 && answered.1 > 100);
}
