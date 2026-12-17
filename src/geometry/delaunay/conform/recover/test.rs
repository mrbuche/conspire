use super::super::{
    super::{DelaunayError, INFINITE, Predicates, test::check},
    Boundary, Constraints, Delaunay,
    test::{bent, delaunay, schonhardt, slit, tetrahedron, torus, turned},
};
use crate::hash::FxHashSet;
use crate::{
    geometry::{
        Coordinates,
        mesh::{Watertight, test::sphere},
        predicates::test::Lcg,
    },
    math::{CrossProduct, Tensor, assert::AssertionError},
    units::Angle,
};
use core::{array::from_fn, cmp::Ordering};

fn volume(delaunay: &Delaunay<3>) -> f64 {
    (0..delaunay.number_of_elements())
        .map(|element| {
            let [a, b, c, d] = delaunay
                .element(element)
                .map(|node| &delaunay.points()[node]);
            let [u, v, w] = [b - a, c - a, d - a];
            u.cross(v) * w
        })
        .map(|product| product.value())
        .sum()
}

fn recovered(solid: &Watertight) -> Result<bool, AssertionError> {
    let mut delaunay = delaunay(solid)?;
    let report = delaunay.conform(solid, Boundary::Exact, 20_000)?;
    assert!(report.unrecovered.is_empty());
    let missing = !delaunay.conformity(solid).is_conforming();
    let before = volume(&delaunay);
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let protected = delaunay.recover(&constraints)?;
    check(&delaunay)?;
    assert!(delaunay.conformity(solid).is_conforming());
    assert!((volume(&delaunay) - before).abs() < 1e-9 * before);
    let used: Vec<bool> = (0..delaunay.points().len())
        .map(|node| delaunay.nodes.contains(&node))
        .collect();
    assert!(used.iter().all(|&used| used));
    assert_eq!(protected.len(), delaunay.len());
    let splits = delaunay.splits_by_segment();
    let triangles: usize = constraints
        .facets
        .iter()
        .map(|facet| delaunay.facet_triangles(facet, &splits).len())
        .sum();
    assert_eq!(
        protected.iter().flatten().filter(|&&marked| marked).count(),
        2 * triangles
    );
    for element in 0..delaunay.number_of_elements() {
        for slot in 0..4 {
            let neighbor = delaunay.neighbors(element)[slot];
            let back = delaunay
                .neighbors(neighbor)
                .iter()
                .position(|&other| other == element)
                .ok_or("a neighbor does not point back")?;
            assert_eq!(protected[element][slot], protected[neighbor][back]);
            let apex = delaunay.nodes(neighbor)[back];
            if !protected[element][slot] && apex != INFINITE {
                let own: [usize; 4] = from_fn(|slot| delaunay.nodes(element)[slot]);
                let nodes = [own[0], own[1], own[2], own[3], apex];
                assert_eq!(
                    delaunay.ball_nodes(|slot| (nodes[slot], &delaunay.points()[nodes[slot]])),
                    Ordering::Less,
                    "{apex} is in the sphere of {own:?}"
                )
            }
        }
    }
    let elements = delaunay.number_of_elements();
    assert_eq!(delaunay.recover(&constraints)?, protected);
    assert_eq!(delaunay.number_of_elements(), elements);
    Ok(missing)
}

#[test]
fn the_facets_of_a_surface_are_recovered() -> Result<(), AssertionError> {
    let mut missing = 0;
    for solid in [
        schonhardt(),
        bent(),
        torus(7, 4),
        slit(),
        turned(&slit(), Angle::radians(0.37)),
        turned(&bent(), Angle::radians(0.37)),
    ] {
        missing += usize::from(recovered(&solid)?);
    }
    assert!(missing > 1);
    Ok(())
}

#[test]
fn a_facet_with_a_point_in_it_that_is_not_of_the_surface_is_not_recovered()
-> Result<(), AssertionError> {
    let solid = tetrahedron();
    let mut delaunay = delaunay(&solid)?;
    delaunay.insert([0.25, 0.25, 0.0].into())?;
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    assert_eq!(
        delaunay.recover(&constraints),
        Err(DelaunayError::Unrecovered([0, 1, 2]))
    );
    check(&delaunay)?;
    Ok(())
}

type Body = (Vec<[f64; 3]>, Vec<[usize; 3]>);

fn flattened(
    random: &mut Lcg,
    [stacks, slices]: [usize; 2],
    [flat, lift, wobble, tilt]: [f64; 4],
) -> Result<Body, AssertionError> {
    let sphere = Watertight::new(sphere(stacks, slices, 1.0))?;
    let (sine, cosine) = tilt.sin_cos();
    let mut jitter = || wobble * (random.unit() - 0.5);
    let points = sphere
        .mesh()
        .coordinates()
        .iter()
        .map(|point| {
            let [x, y, z] = [
                3.0 * point[0].value(),
                3.0 * point[1].value(),
                flat * point[2].value(),
            ];
            [
                x + jitter(),
                cosine * y - sine * z + jitter(),
                sine * y + cosine * z + lift + jitter(),
            ]
        })
        .collect();
    Ok((points, sphere.faces().to_vec()))
}

fn stacked(seed: u64) -> Result<Watertight, AssertionError> {
    let mut random = Lcg(seed);
    let size = [[3, 5], [4, 6], [3, 8], [5, 7]][seed as usize % 4];
    let flat = [0.1, 0.3, 0.6][(seed as usize / 4) % 3];
    let gap = [0.1, 0.4, 1.0][(seed as usize / 12) % 3];
    let wobble = [0.0, 0.05, 0.3][(seed as usize / 36) % 3];
    let tilt = 0.03 * ((seed / 108) % 4) as f64;
    let (mut points, mut faces) = flattened(&mut random, size, [flat, 0.0, wobble, 0.0])?;
    let (above, other) = flattened(&mut random, size, [flat, 2.0 * flat + gap, wobble, tilt])?;
    let base = points.len();
    points.extend(above);
    faces.extend(other.iter().map(|face| face.map(|node| node + base)));
    let coordinates: Coordinates<3> = points.iter().map(|&point| point.into()).collect();
    Ok(Watertight::new((faces, coordinates).into())?)
}

#[test]
fn facets_with_parts_that_share_tetrahedra_or_that_have_no_edge_to_start_from_are_recovered()
-> Result<(), AssertionError> {
    let mut overlapping = 0;
    for seed in [255, 469, 36, 144, 579, 292] {
        let solid = stacked(seed)?;
        let mut delaunay = delaunay(&solid)?;
        delaunay.conform(&solid, Boundary::Exact, 20_000)?;
        let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
        let mut seen = FxHashSet::default();
        overlapping += usize::from(
            delaunay
                .crossed(&constraints)
                .iter()
                .any(|part| part.elements.iter().any(|&element| !seen.insert(element))),
        );
        recovered(&solid)?;
    }
    assert!(overlapping > 2);
    Ok(())
}
