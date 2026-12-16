use super::{
    super::{
        super::{Delaunay, Predicates},
        Boundary, Constraints,
        test::{bent, delaunay, schonhardt, surface, torus},
    },
    Splits, sides,
};
use crate::{
    geometry::mesh::{
        Watertight,
        test::{cuboid, watertight},
    },
    math::{CrossProduct, Tensor},
};
use alloc::collections::BTreeSet;

fn pyramid() -> Watertight {
    surface(
        &[
            [0.0, 0.0, 0.0],
            [2.0, -0.5, 0.0],
            [4.0, 0.0, 0.0],
            [2.0, 3.0, 0.0],
            [2.0, 1.0, 1.0],
        ],
        &[
            [0, 2, 1],
            [0, 3, 2],
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
        ],
    )
}

fn turned(solid: &Watertight) -> Watertight {
    let (sine, cosine) = 0.37_f64.sin_cos();
    let points: Vec<[f64; 3]> = solid
        .mesh()
        .coordinates()
        .iter()
        .map(|point| {
            let [x, y, z] = [0, 1, 2].map(|axis| point[axis].value());
            let (x, y) = (cosine * x - sine * y, sine * x + cosine * y);
            [x, cosine * y - sine * z, sine * y + cosine * z]
        })
        .collect();
    surface(&points, solid.faces())
}

fn sorted(mut triangle: [usize; 3]) -> [usize; 3] {
    triangle.sort_unstable();
    triangle
}

fn area(delaunay: &Delaunay<3>, triangles: &[[usize; 3]]) -> f64 {
    triangles
        .iter()
        .map(|triangle| {
            let [a, b, c] = triangle.map(|node| &delaunay.points()[node]);
            (b - a).cross(c - a).norm().value() / 2.0
        })
        .sum()
}

fn triangulated(solid: &Watertight) -> (Delaunay<3>, usize) {
    let mut delaunay = delaunay(solid);
    let report = delaunay.conform(solid, Boundary::Exact, 10_000).unwrap();
    assert!(report.unrecovered.is_empty());
    let splits: Splits = delaunay.splits_by_segment();
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let mut pieces = BTreeSet::new();
    let mut outlines = BTreeSet::new();
    let mut total = 0;
    constraints.segments.iter().for_each(|&[a, b]| {
        let mut nodes = vec![a];
        nodes.extend(splits.get(&[a, b]).into_iter().flatten());
        nodes.push(b);
        nodes.windows(2).for_each(|ends| {
            pieces.insert([ends[0].min(ends[1]), ends[0].max(ends[1])]);
        })
    });
    constraints.facets.iter().for_each(|facet| {
        let triangles = delaunay.facet_triangles(facet, &splits);
        total += triangles.len();
        let whole = area(&delaunay, &facet.triangles);
        assert!((area(&delaunay, &triangles) - whole).abs() < 1e-12 * whole);
        let directed: BTreeSet<[usize; 2]> = triangles
            .iter()
            .flat_map(|&triangle| sides(triangle))
            .collect();
        assert_eq!(directed.len(), 3 * triangles.len());
        directed
            .iter()
            .filter(|&&[u, v]| !directed.contains(&[v, u]))
            .for_each(|&[u, v]| {
                outlines.insert([u.min(v), u.max(v)]);
            });
        let points = delaunay.points();
        let off = (0..points.len())
            .find(|&node| {
                delaunay.orient_nodes(|slot| {
                    let node = if slot == 3 { node } else { triangles[0][slot] };
                    (node, &points[node])
                }) != core::cmp::Ordering::Equal
            })
            .unwrap();
        triangles.iter().for_each(|&triangle| {
            let [a, b, c] = triangle;
            let side = delaunay.orient_nodes(|slot| {
                let node = [a, b, c, off][slot];
                (node, &points[node])
            });
            triangles.iter().for_each(|&other| {
                if other.iter().filter(|node| triangle.contains(node)).count() == 2 {
                    let &apex = other.iter().find(|node| !triangle.contains(node)).unwrap();
                    assert_ne!(
                        delaunay.ball_nodes(|slot| {
                            let node = [a, b, c, off, apex][slot];
                            (node, &points[node])
                        }),
                        side,
                        "{apex} is in the circle of {triangle:?}"
                    )
                }
            })
        })
    });
    assert_eq!(outlines, pieces);
    (delaunay, total)
}

#[test]
fn a_diagonal_that_is_not_delaunay_is_flipped() {
    let solid = pyramid();
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let base = constraints
        .facets
        .iter()
        .find(|facet| facet.triangles.len() == 2)
        .unwrap();
    let mut triangles: Vec<[usize; 3]> = delaunay(&solid)
        .facet_triangles(base, &Splits::default())
        .into_iter()
        .map(sorted)
        .collect();
    triangles.sort_unstable();
    assert_eq!(triangles, [[0, 1, 3], [1, 2, 3]]);
    assert!(delaunay(&solid).conformity(&solid).is_conforming());
}

#[test]
fn facets_are_triangulated_with_their_split_segments() {
    for solid in [
        pyramid(),
        bent(),
        schonhardt(),
        torus(12, 6),
        watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0])),
    ] {
        triangulated(&solid);
        triangulated(&turned(&solid));
    }
}

#[test]
fn a_split_segment_is_there_and_its_facets_are_told_by_their_triangles() {
    for solid in [schonhardt(), turned(&schonhardt()), torus(12, 6)] {
        let (delaunay, total) = triangulated(&solid);
        let conformity = delaunay.conformity(&solid);
        assert!(conformity.segments.is_empty());
        let faces: BTreeSet<[usize; 3]> = (0..delaunay.number_of_elements())
            .flat_map(|element| {
                let [a, b, c, d] = delaunay.element(element);
                [[a, b, c], [a, b, d], [a, c, d], [b, c, d]].map(sorted)
            })
            .collect();
        let splits = delaunay.splits_by_segment();
        let mut missing: Vec<[usize; 3]> =
            Constraints::of(solid.faces(), solid.mesh().coordinates())
                .facets
                .iter()
                .flat_map(|facet| delaunay.facet_triangles(facet, &splits))
                .map(sorted)
                .filter(|triangle| !faces.contains(triangle))
                .collect();
        let mut reported: Vec<[usize; 3]> = conformity.facets.iter().flatten().copied().collect();
        reported.sort_unstable();
        missing.sort_unstable();
        assert_eq!(reported, missing);
        assert!(reported.len() < total);
    }
}
