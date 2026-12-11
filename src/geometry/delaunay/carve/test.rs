use super::super::{Delaunay, test::coordinates};
use crate::{
    geometry::{
        Coordinate, Coordinates,
        csg::{Sphere, Torus},
        mesh::{
            Connectivity, Mesh, Verdict,
            test::{sphere, watertight},
        },
        predicates::test::Lcg,
        solid::{Projection, SolidOracle},
    },
    math::{Quantity, Tensor, TensorVec},
    units::Length,
};
use core::{array::from_fn, f64::consts::PI};

fn fibonacci(count: usize) -> Vec<[f64; 3]> {
    let golden = PI * (3.0 - 5f64.sqrt());
    (0..count)
        .map(|node| {
            let z = 1.0 - 2.0 * (node as f64 + 0.5) / count as f64;
            let radius = (1.0 - z * z).sqrt();
            let angle = golden * node as f64;
            [radius * angle.cos(), radius * angle.sin(), z]
        })
        .collect()
}

fn lattice(extent: f64, spacing: f64, keep: impl Fn(&Coordinate<3>) -> bool) -> Vec<[f64; 3]> {
    let count = (2.0 * extent / spacing).ceil() as i64;
    (0..=count)
        .flat_map(|i| (0..=count).flat_map(move |j| (0..=count).map(move |k| [i, j, k])))
        .map(|cell| cell.map(|index| -extent + index as f64 * spacing))
        .filter(|&point| keep(&point.into()))
        .collect()
}

fn volume<const D: usize>(mesh: &Mesh<D>) -> f64 {
    mesh.volumes().iter().flatten().sum()
}

#[test]
fn a_ball_is_carved_to_about_its_volume() {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0)).unwrap();
    let mut points = fibonacci(800);
    points.extend(lattice(1.0, 0.2, |point| {
        ball.signed_distance(point) < Length::meters(-0.13)
    }));
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let carved = delaunay.carve(&ball);
    let (found, wanted) = (volume(&carved), 4.0 / 3.0 * PI);
    assert!(
        ((found - wanted) / wanted).abs() < 0.03,
        "{found} against {wanted}"
    );
}

#[test]
fn a_torus_is_carved_to_its_volume_and_not_that_of_its_hull() {
    let (major, minor) = (1.0, 0.35);
    let torus = Torus::new(
        [0.0; 3].into(),
        crate::geometry::Direction::const_from([0.0, 0.0, 1.0]),
        Length::meters(major),
        Length::meters(minor),
    )
    .unwrap();
    let mut points: Vec<[f64; 3]> = (0..64)
        .flat_map(|i| {
            (0..16).map(move |j| {
                let (u, v) = (2.0 * PI * i as f64 / 64.0, 2.0 * PI * j as f64 / 16.0);
                let ring = major + minor * v.cos();
                [ring * u.cos(), ring * u.sin(), minor * v.sin()]
            })
        })
        .collect();
    points.extend(lattice(major + minor, 0.15, |point| {
        torus.signed_distance(point) < Length::meters(-0.1)
    }));
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let carved = delaunay.carve(&torus);
    let hull = volume(&Mesh::from(
        Delaunay::try_from(coordinates(&points)).unwrap(),
    ));
    let (found, wanted) = (volume(&carved), 2.0 * PI * PI * major * minor * minor);
    assert!(
        ((found - wanted) / wanted).abs() < 0.05,
        "{found} against {wanted}"
    );
    assert!(found < 0.7 * hull)
}

#[test]
fn a_watertight_tessellation_is_carved_to_about_its_enclosed_volume() {
    let solid = watertight(sphere(10, 16, 1.0));
    let mut points: Coordinates<3> = solid.tessellation().mesh().coordinates().clone();
    lattice(1.0, 0.2, |point| {
        solid.signed_distance(point) < Length::meters(-0.13)
    })
    .into_iter()
    .for_each(|point| points.push(point.into()));
    let delaunay = Delaunay::try_from(points).unwrap();
    let carved = delaunay.carve(&solid);
    let wanted = solid.enclosed_volume().value();
    assert!(((volume(&carved) - wanted) / wanted).abs() < 0.03);
}

struct Slab;

impl SolidOracle for Slab {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        Length::meters((point[0].value() + point[1].value() + point[2].value() - 1.5) / 3f64.sqrt())
    }
    fn project(&self, _: &Coordinate<3>) -> Option<Projection> {
        None
    }
}

#[test]
fn the_tetrahedra_kept_are_those_with_their_centroids_inside() {
    let mut random = Lcg(12);
    let points: Vec<[f64; 3]> = (0..200).map(|_| from_fn(|_| random.unit())).collect();
    let delaunay = Delaunay::try_from(coordinates(&points)).unwrap();
    let carved = delaunay.carve(&Slab);
    let mut expected: Vec<[usize; 4]> = (0..delaunay.number_of_elements())
        .map(|element| delaunay.element(element))
        .filter(|nodes| {
            nodes
                .iter()
                .map(|&node| points[node].iter().sum::<f64>())
                .sum::<f64>()
                / 4.0
                < 1.5
        })
        .collect();
    assert!(!expected.is_empty() && expected.len() < delaunay.number_of_elements());
    let kept = match carved.iter().collect::<Vec<_>>()[..] {
        [Connectivity::Tetrahedral(block)] => block.iter().copied().collect::<Vec<_>>(),
        _ => panic!("not one block of tetrahedra"),
    };
    expected.sort_unstable();
    let mut kept = kept;
    kept.sort_unstable();
    assert_eq!(kept, expected);
    assert_eq!(carved.coordinates().len(), points.len())
}
