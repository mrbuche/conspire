use super::super::{
    Delaunay, Refinement,
    test::{check, coordinates},
};
use crate::math::assert::AssertionError;
use crate::{
    geometry::{
        Coordinate, Coordinates, Direction,
        csg::{Sphere, Torus},
        mesh::{
            Connectivity, Mesh, Verdict,
            test::{sphere, watertight},
        },
        oracle::{Projection, SolidOracle, SurfaceOracle},
        predicates::test::Lcg,
    },
    math::{Quantity, Tensor, TensorVec},
    units::Length,
};
use alloc::collections::{BTreeMap, BTreeSet};
use core::{array::from_fn, f64::consts::PI};

pub(in super::super) fn fibonacci(count: usize) -> Vec<[f64; 3]> {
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

pub(in super::super) fn lattice(
    extent: f64,
    spacing: f64,
    keep: impl Fn(&Coordinate<3>) -> bool,
) -> Vec<[f64; 3]> {
    let count = (2.0 * extent / spacing).ceil() as i64;
    (0..=count)
        .flat_map(|i| (0..=count).flat_map(move |j| (0..=count).map(move |k| [i, j, k])))
        .map(|cell| cell.map(|index| -extent + index as f64 * spacing))
        .filter(|&point| keep(&point.into()))
        .collect()
}

pub(in super::super) fn volume<const D: usize>(mesh: &Mesh<D>) -> f64 {
    mesh.volumes().iter().flatten().sum()
}

#[test]
fn a_ball_is_carved_to_about_its_volume() -> Result<(), AssertionError> {
    let ball = Sphere::new([0.0; 3].into(), Length::meters(1.0))?;
    let mut points = fibonacci(800);
    points.extend(lattice(1.0, 0.2, |point| {
        ball.signed_distance(point) < Length::meters(-0.13)
    }));
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    let carved = delaunay.carve(&ball);
    let (found, wanted) = (volume(&carved), 4.0 / 3.0 * PI);
    assert!(
        ((found - wanted) / wanted).abs() < 0.03,
        "{found} against {wanted}"
    );
    Ok(())
}

#[test]
fn a_torus_is_carved_to_its_volume_and_not_that_of_its_hull() -> Result<(), AssertionError> {
    let (major, minor) = (1.0, 0.35);
    let torus = Torus::new(
        [0.0; 3].into(),
        Direction::const_from([0.0, 0.0, 1.0]),
        Length::meters(major),
        Length::meters(minor),
    )?;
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
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    let carved = delaunay.carve(&torus);
    let hull = volume(&Mesh::from(Delaunay::try_from(coordinates(&points))?));
    let (found, wanted) = (volume(&carved), 2.0 * PI * PI * major * minor * minor);
    assert!(
        ((found - wanted) / wanted).abs() < 0.05,
        "{found} against {wanted}"
    );
    assert!(found < 0.7 * hull);
    Ok(())
}

#[test]
fn a_watertight_tessellation_is_carved_to_about_its_enclosed_volume() -> Result<(), AssertionError>
{
    let solid = watertight(sphere(24, 48, 1.0));
    let mut points: Coordinates<3> = solid.tessellation().mesh().coordinates().clone();
    lattice(1.0, 0.2, |point| {
        solid.signed_distance(point) < Length::meters(-0.13)
    })
    .into_iter()
    .for_each(|point| points.push(point.into()));
    let delaunay = Delaunay::try_from(points)?;
    let carved = delaunay.carve(&solid);
    let wanted = solid.enclosed_volume().value();
    let found = volume(&carved);
    assert!(
        ((found - wanted) / wanted).abs() < 0.03,
        "{found} against {wanted}"
    );
    Ok(())
}

struct Slab;

impl SolidOracle for Slab {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        Length::meters((point[0].value() + point[1].value() + point[2].value() - 1.5) / 3f64.sqrt())
    }
}

impl SurfaceOracle for Slab {
    fn project(&self, _: &Coordinate<3>) -> Option<Projection> {
        None
    }
}

#[test]
fn the_tetrahedra_kept_are_those_with_their_circumcenters_inside() -> Result<(), AssertionError> {
    let mut random = Lcg(12);
    let points: Vec<[f64; 3]> = (0..200).map(|_| from_fn(|_| random.unit())).collect();
    let delaunay = Delaunay::try_from(coordinates(&points))?;
    let carved = delaunay.carve(&Slab);
    let mut expected: Vec<[usize; 4]> = (0..delaunay.number_of_elements())
        .filter(|&element| {
            let center = delaunay.circumcenter(element);
            (0..3).map(|axis| center[axis].value()).sum::<f64>() < 1.5
        })
        .map(|element| delaunay.element(element))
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
    assert_eq!(carved.coordinates().len(), points.len());
    Ok(())
}

fn tetrahedra(mesh: &Mesh<3>) -> Vec<[usize; 4]> {
    match mesh.iter().collect::<Vec<_>>()[..] {
        [Connectivity::Tetrahedral(block)] => block.iter().copied().collect(),
        _ => panic!("not one block of tetrahedra"),
    }
}

pub(in super::super) fn boundary(mesh: &Mesh<3>) -> BTreeSet<[usize; 3]> {
    let mut uses = BTreeMap::new();
    for nodes in tetrahedra(mesh) {
        for skip in 0..4 {
            let mut face: [usize; 3] = from_fn(|slot| nodes[slot + (slot >= skip) as usize]);
            face.sort_unstable();
            *uses.entry(face).or_insert(0) += 1;
        }
    }
    uses.into_iter()
        .filter(|&(_, count)| count == 1)
        .map(|(face, _)| face)
        .collect()
}

fn refined_in(
    solid: &impl SolidOracle,
    points: &[[f64; 3]],
    ratio: f64,
    size: f64,
    limit: usize,
) -> Result<usize, AssertionError> {
    let mut delaunay = Delaunay::try_from(coordinates(points))?;
    let before = delaunay.carve(solid);
    let (after, report) = delaunay.refine_in(solid, &Refinement::new(ratio, limit), |_| {
        Length::meters(size)
    });
    check(&delaunay)?;
    assert!(report.added > 0);
    assert_eq!(after.coordinates().len(), points.len() + report.added);
    assert!(tetrahedra(&after).len() > tetrahedra(&before).len());
    assert!((volume(&after) - volume(&before)).abs() < 1e-9 * volume(&before));
    assert_eq!(boundary(&after), boundary(&before));
    Ok(report.added)
}

#[test]
fn a_torus_is_refined_inside_with_the_same_boundary_and_volume() -> Result<(), AssertionError> {
    let (major, minor) = (1.0, 0.35);
    let torus = Torus::new(
        [0.0; 3].into(),
        Direction::const_from([0.0, 0.0, 1.0]),
        Length::meters(major),
        Length::meters(minor),
    )?;
    let mut points: Vec<[f64; 3]> = (0..48)
        .flat_map(|i| {
            (0..12).map(move |j| {
                let (u, v) = (2.0 * PI * i as f64 / 48.0, 2.0 * PI * j as f64 / 12.0);
                let ring = major + minor * v.cos();
                [ring * u.cos(), ring * u.sin(), minor * v.sin()]
            })
        })
        .collect();
    points.extend(lattice(major + minor, 0.3, |point| {
        torus.signed_distance(point) < Length::meters(-0.15)
    }));
    assert!(refined_in(&torus, &points, 2.0, 0.2, 3000)? > 40);
    Ok(())
}

struct Notched;

impl SolidOracle for Notched {
    fn signed_distance(&self, point: &Coordinate<3>) -> Quantity<Length> {
        let [x, y, z] = from_fn(|axis| point[axis].value());
        let box_distance = |center: [f64; 2], half: [f64; 2]| {
            ((x - center[0]).abs() - half[0])
                .max((y - center[1]).abs() - half[1])
                .max(z.abs() - 1.0)
        };
        Length::meters(
            box_distance([0.0, -0.5], [1.0, 0.5]).min(box_distance([-0.5, 0.0], [0.5, 1.0])),
        )
    }
}

impl SurfaceOracle for Notched {
    fn project(&self, _: &Coordinate<3>) -> Option<Projection> {
        None
    }
}

#[test]
fn a_cube_with_a_concave_edge_is_refined_inside_with_the_same_boundary_and_volume()
-> Result<(), AssertionError> {
    let points = lattice(1.0, 0.25, |point| {
        !(point[0].value() > 0.0 && point[1].value() > 0.0)
    });
    assert!(refined_in(&Notched, &points, 2.0, 0.15, 3000)? > 50);
    Ok(())
}

fn straddling_points() -> Vec<[f64; 3]> {
    let mut random = Lcg(40);
    (0..60).map(|_| from_fn(|_| random.unit())).collect()
}

#[test]
fn the_tetrahedra_that_replace_those_inside_are_inside_even_where_their_circumcenters_are_not()
-> Result<(), AssertionError> {
    let points = straddling_points();
    assert!(refined_in(&Slab, &points, 1.2, f64::INFINITY, 1500)? > 10);
    let mut delaunay = Delaunay::try_from(coordinates(&points))?;
    let (kept, _) = delaunay.refine_in(&Slab, &Refinement::new(1.2, 1500), |_| {
        Quantity::new(f64::INFINITY)
    });
    let carved = delaunay.carve(&Slab);
    assert_ne!(tetrahedra(&kept).len(), tetrahedra(&carved).len());
    Ok(())
}

pub(in super::super) fn even_torus(major: f64, minor: f64, spacing: f64) -> Vec<[f64; 3]> {
    let rings = (2.0 * PI * minor / spacing).round() as usize;
    (0..rings)
        .flat_map(|ring| {
            let v = 2.0 * PI * ring as f64 / rings as f64;
            let radius = major + minor * v.cos();
            let count = (2.0 * PI * radius / spacing).round() as usize;
            (0..count).map(move |step| {
                let u = 2.0 * PI * (step as f64 + 0.5 * (ring % 2) as f64) / count as f64;
                [radius * u.cos(), radius * u.sin(), minor * v.sin()]
            })
        })
        .collect()
}

#[test]
fn the_boundary_of_a_torus_follows_its_surface_on_its_concave_half_too()
-> Result<(), AssertionError> {
    let (major, minor, spacing) = (1.0, 0.35, 0.07);
    let torus = Torus::new(
        [0.0; 3].into(),
        crate::geometry::Direction::const_from([0.0, 0.0, 1.0]),
        Length::meters(major),
        Length::meters(minor),
    )?;
    let points = even_torus(major, minor, spacing);
    let carved = Delaunay::try_from(coordinates(&points))?.carve(&torus);
    let at = |node: usize| points[node];
    let (mut inner, mut outer) = (0, 0);
    for face in boundary(&carved) {
        let [a, b, c] = face.map(at);
        let centroid: Coordinate<3> = from_fn(|axis| (a[axis] + b[axis] + c[axis]) / 3.0).into();
        assert!(torus.signed_distance(&centroid).value().abs() < 0.005);
        let length = |p: [f64; 3], q: [f64; 3]| {
            (0..3)
                .map(|axis| (p[axis] - q[axis]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        assert!(length(a, b).max(length(b, c)).max(length(c, a)) < 1.6 * spacing);
        let radial = (centroid[0].value().powi(2) + centroid[1].value().powi(2)).sqrt();
        if radial < major {
            inner += 1
        } else {
            outer += 1
        }
    }
    assert!(inner > 1500 && outer > 2500, "{inner} {outer}");
    Ok(())
}
