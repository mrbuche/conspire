use super::{super::Delaunay, Conformity, Constraints};
use crate::math::assert::AssertionError;
use crate::{
    geometry::{
        Coordinates,
        mesh::{
            Tessellation, Watertight,
            test::{cuboid, sphere, watertight},
        },
        predicates::{orient3d, test::Lcg},
    },
    math::{CrossProduct, Quantity, Reference, Tensor, TensorRank2},
    units::Angle,
};
use alloc::collections::BTreeSet;
use core::{cmp::Ordering, f64::consts::TAU};

type Rotation = TensorRank2<3, Reference, Reference>;

pub(super) fn blunt() -> Watertight {
    let points: Vec<[f64; 3]> = [0.0, 4.0]
        .iter()
        .flat_map(|&z| {
            [[0.0, 0.0], [10.0, 0.0], [5.0, 1.0]]
                .iter()
                .map(move |&[x, y]| [x, y, z])
        })
        .collect();
    surface(
        &points,
        &[
            [0, 2, 1],
            [3, 4, 5],
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
            [2, 0, 3],
            [2, 3, 5],
        ],
    )
}

pub(super) fn empty_balls(delaunay: &Delaunay<3>) -> Result<(), AssertionError> {
    for element in 0..delaunay.elements {
        for &neighbor in delaunay.neighbors(element).iter() {
            if delaunay.infinite(neighbor).is_none() {
                let &opposite = delaunay
                    .nodes(neighbor)
                    .iter()
                    .find(|node| !delaunay.nodes(element).contains(node))
                    .ok_or("a neighbor has no node of its own")?;
                assert!(
                    !delaunay.conflicts(element, opposite, &delaunay.points[opposite]),
                    "{opposite} is in the ball of {element}"
                )
            }
        }
    }
    Ok(())
}

pub(super) fn surface(points: &[[f64; 3]], faces: &[[usize; 3]]) -> Watertight {
    let coordinates: Coordinates<3> = points.iter().map(|&point| point.into()).collect();
    watertight((faces.to_vec(), coordinates).into())
}

pub(super) fn tetrahedron() -> Watertight {
    surface(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    )
}

pub(super) fn schonhardt() -> Watertight {
    let corner = |turn: f64, height: f64| [turn.cos(), turn.sin(), height];
    let points: Vec<[f64; 3]> = [(0.0, 0.0), (TAU / 12.0, 1.0)]
        .iter()
        .flat_map(|&(twist, height)| {
            (0..3).map(move |i| corner(twist + TAU * i as f64 / 3.0, height))
        })
        .collect();
    let mut faces = vec![[0, 2, 1], [3, 4, 5]];
    (0..3).for_each(|i| {
        let j = (i + 1) % 3;
        faces.push([i, j, 3 + j]);
        faces.push([i, 3 + j, 3 + i]);
    });
    surface(&points, &faces)
}

pub(super) fn torus(around: usize, across: usize) -> Watertight {
    let points: Vec<[f64; 3]> = (0..around)
        .flat_map(|i| {
            (0..across).map(move |j| {
                let (u, v) = (
                    TAU * i as f64 / around as f64,
                    TAU * j as f64 / across as f64,
                );
                let ring = 1.0 + 0.35 * v.cos();
                [ring * u.cos(), ring * u.sin(), 0.35 * v.sin()]
            })
        })
        .collect();
    let node = |i: usize, j: usize| (i % around) * across + j % across;
    let faces: Vec<[usize; 3]> = (0..around)
        .flat_map(|i| (0..across).map(move |j| (i, j)))
        .flat_map(|(i, j)| {
            [
                [node(i, j), node(i + 1, j), node(i + 1, j + 1)],
                [node(i, j), node(i + 1, j + 1), node(i, j + 1)],
            ]
        })
        .collect();
    surface(&points, &faces)
}

pub(super) fn turned(solid: &Watertight, angle: Quantity<Angle>) -> Watertight {
    let (sine, cosine) = (angle.sin().value(), angle.cos().value());
    let about_z: Rotation = [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]].into();
    let about_x: Rotation = [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]].into();
    let points: Coordinates<3> = solid
        .mesh()
        .coordinates()
        .iter()
        .map(|point| &about_x * (&about_z * point))
        .collect();
    watertight((solid.faces().to_vec(), points).into())
}

pub(super) fn slit() -> Watertight {
    let outline = [
        [0.0, 0.0],
        [10.0, 0.0],
        [10.0, 1.0],
        [1.0, 1.0],
        [1.0, 1.2],
        [10.0, 1.2],
        [10.0, 2.2],
        [0.0, 2.2],
    ];
    let points = [0.0, 1.5]
        .iter()
        .flat_map(|&z| outline.iter().map(move |&[x, y]| [x, y, z]))
        .collect::<Vec<_>>();
    let mut faces = Vec::new();
    [
        [0, 1, 3],
        [1, 2, 3],
        [0, 3, 7],
        [3, 4, 7],
        [4, 5, 7],
        [5, 6, 7],
    ]
    .iter()
    .for_each(|&[a, b, c]| {
        faces.push([a, c, b]);
        faces.push([a + 8, b + 8, c + 8]);
    });
    (0..8).for_each(|i| {
        let j = (i + 1) % 8;
        faces.push([i, j, j + 8]);
        faces.push([i, j + 8, i + 8]);
    });
    surface(&points, &faces)
}

pub(super) fn delaunay(solid: &Watertight) -> Result<Delaunay<3>, AssertionError> {
    Ok(Delaunay::try_from(solid.mesh().coordinates().clone())?)
}

fn has(delaunay: &Delaunay<3>, nodes: &[usize]) -> bool {
    (0..delaunay.number_of_elements()).any(|element| {
        let element = delaunay.element(element);
        nodes.iter().all(|node| element.contains(node))
    })
}

fn area(delaunay: &Delaunay<3>, triangle: [usize; 3]) -> f64 {
    let [a, b, c] = triangle.map(|node| &delaunay.points()[node]);
    (b - a).cross(c - a).norm().value() / 2.0
}

fn filled(delaunay: &Delaunay<3>, triangles: &[[usize; 3]]) -> bool {
    let points = delaunay.points();
    let [a, b, c] = triangles[0].map(|node| &points[node]);
    let normal = (b - a).cross(c - a);
    let mut faces = BTreeSet::new();
    (0..delaunay.number_of_elements()).for_each(|element| {
        let [p, q, r, s] = delaunay.element(element);
        [[p, q, r], [p, q, s], [p, r, s], [q, r, s]]
            .into_iter()
            .for_each(|mut face| {
                face.sort_unstable();
                if face
                    .iter()
                    .all(|&node| orient3d(a, b, c, &points[node]) == Ordering::Equal)
                {
                    let [x, y, z] = face.map(|node| &points[node]);
                    let middle = (x + y) * (1.0 / 3.0) + z * (1.0 / 3.0);
                    let inside = triangles.iter().any(|triangle| {
                        let [u, v, w] = triangle.map(|node| &points[node]);
                        [(u, v), (v, w), (w, u)].iter().all(|&(from, to)| {
                            let side = (to - from).cross(&middle - from) * &normal;
                            let turn = (v - u).cross(w - u) * &normal;
                            side.value() * turn.value() >= 0.0
                        })
                    });
                    if inside {
                        faces.insert(face);
                    }
                }
            })
    });
    let found: f64 = faces.iter().map(|&face| area(delaunay, face)).sum();
    let wanted: f64 = triangles.iter().map(|&face| area(delaunay, face)).sum();
    (found - wanted).abs() < 1e-9 * wanted
}

fn check(solid: &Watertight) -> Result<Conformity, AssertionError> {
    let delaunay = delaunay(solid)?;
    let conformity = delaunay.conformity(solid);
    let constraints = constraints(solid);
    constraints.segments.iter().for_each(|segment| {
        assert_eq!(
            conformity.segments.contains(segment),
            !has(&delaunay, segment),
            "{segment:?}"
        )
    });
    constraints.facets.iter().for_each(|facet| {
        assert_eq!(
            conformity.facets.iter().any(|missing| {
                missing.iter().all(|triangle| {
                    triangle
                        .iter()
                        .all(|node| facet.triangles.iter().flatten().any(|other| other == node))
                })
            }),
            !filled(&delaunay, &facet.triangles),
            "{:?}",
            facet.triangles
        )
    });
    let points = delaunay.points();
    conformity.segments.iter().for_each(|segment| {
        let [a, b] = segment.map(|node| &points[node]);
        let center = (a + b) * 0.5;
        let radius = (a - b).norm().value() / 2.0;
        assert!(
            points.iter().enumerate().any(|(node, point)| {
                !segment.contains(&node)
                    && (point - &center).norm().value() <= radius * (1.0 + 1e-12)
            }),
            "{segment:?}"
        )
    });
    Ok(conformity)
}

fn constraints(solid: &Watertight) -> Constraints {
    Constraints::of(solid.faces(), solid.mesh().coordinates())
}

pub(super) fn bent() -> Watertight {
    let outline = [
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [0.0, 2.0],
    ];
    let points: Vec<[f64; 3]> = [0.0, 0.75]
        .iter()
        .flat_map(|&z| outline.iter().map(move |&[x, y]| [x, y, z]))
        .collect();
    let mut faces = Vec::new();
    [[3, 0, 1], [3, 1, 2], [3, 4, 5], [3, 5, 0]]
        .iter()
        .for_each(|&[a, b, c]| {
            faces.push([a, c, b]);
            faces.push([a + 6, b + 6, c + 6]);
        });
    (0..6).for_each(|i| {
        let j = (i + 1) % 6;
        faces.push([i, j, j + 6]);
        faces.push([i, j + 6, i + 6]);
    });
    surface(&points, &faces)
}

#[test]
fn a_box_has_six_facets_and_twelve_segments() {
    let constraints = constraints(&watertight(cuboid([0.0; 3], [1.0; 3])));
    assert_eq!(constraints.facets.len(), 6);
    assert!(
        constraints
            .facets
            .iter()
            .all(|facet| facet.triangles.len() == 2)
    );
    assert_eq!(constraints.segments.len(), 12);
    assert!(constraints.segments.is_sorted_by(|a, b| a < b));
    assert!(constraints.segments.iter().all(|[a, b]| a < b));
}

#[test]
fn the_ends_of_a_bent_prism_are_one_facet_each() {
    let constraints = constraints(&bent());
    assert_eq!(constraints.facets.len(), 8);
    assert_eq!(constraints.segments.len(), 18);
    let mut sizes: Vec<usize> = constraints
        .facets
        .iter()
        .map(|facet| facet.triangles.len())
        .collect();
    sizes.sort_unstable();
    assert_eq!(sizes, [2, 2, 2, 2, 2, 2, 4, 4]);
}

#[test]
fn a_tetrahedron_is_conforming() -> Result<(), AssertionError> {
    assert!(check(&tetrahedron())?.is_conforming());
    Ok(())
}

#[test]
fn a_box_is_conforming_whichever_diagonals_its_faces_were_given() -> Result<(), AssertionError> {
    assert!(check(&watertight(cuboid([0.0; 3], [1.0, 2.0, 3.0])))?.is_conforming());
    Ok(())
}

#[test]
fn a_bent_prism_is_conforming_though_tetrahedra_fill_the_notch() -> Result<(), AssertionError> {
    assert!(check(&bent())?.is_conforming());
    Ok(())
}

#[test]
fn a_point_by_a_face_takes_that_facet_alone() -> Result<(), AssertionError> {
    let solid = tetrahedron();
    let mut delaunay = delaunay(&solid)?;
    delaunay.insert([1.0 / 3.0, 1.0 / 3.0, -0.01].into())?;
    let conformity = delaunay.conformity(&solid);
    assert_eq!(conformity.facets, [vec![[0, 1, 2]]]);
    assert!(conformity.segments.is_empty());
    assert!(!conformity.is_conforming());
    Ok(())
}

#[test]
fn a_point_by_a_face_of_a_box_takes_the_whole_facet() -> Result<(), AssertionError> {
    let solid = watertight(cuboid([0.0; 3], [1.0; 3]));
    let mut delaunay = delaunay(&solid)?;
    delaunay.insert([0.5, 0.5, -0.01].into())?;
    let conformity = delaunay.conformity(&solid);
    assert!(conformity.segments.is_empty());
    assert_eq!(conformity.facets.len(), 1);
    assert_eq!(conformity.facets[0].len(), 2);
    let corners = delaunay.points();
    assert!(
        conformity.facets[0]
            .iter()
            .flatten()
            .all(|&node| corners[node][2].value() == 0.0)
    );
    Ok(())
}

#[test]
fn a_hole_in_the_middle_of_a_facet_is_missing_it_though_its_outline_is_there()
-> Result<(), AssertionError> {
    let faces = [
        [0, 5, 1],
        [0, 4, 5],
        [1, 6, 2],
        [1, 5, 6],
        [2, 4, 0],
        [2, 6, 4],
        [4, 6, 5],
        [0, 1, 3],
        [0, 3, 2],
        [1, 2, 3],
    ];
    let solid = surface(
        &[
            [0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [0.0, 6.0, 0.0],
            [0.0, 0.0, 6.0],
            [1.5, 1.5, 0.0],
            [3.0, 1.5, 0.0],
            [1.5, 3.0, 0.0],
        ],
        &faces,
    );
    let mut delaunay = delaunay(&solid)?;
    assert!(delaunay.conformity(&solid).is_conforming());
    delaunay.insert([2.0, 2.0, -0.05].into())?;
    let conformity = delaunay.conformity(&solid);
    assert!(conformity.segments.is_empty());
    assert_eq!(conformity.facets.len(), 1);
    assert!((1..=7).contains(&conformity.facets[0].len()));
    assert!(!filled(&delaunay, &conformity.facets[0]));
    Ok(())
}

#[test]
fn a_schonhardt_polyhedron_is_missing_a_reflex_edge() -> Result<(), AssertionError> {
    let conformity = check(&schonhardt())?;
    assert!(!conformity.segments.is_empty());
    assert!(!conformity.facets.is_empty());
    assert!(
        conformity
            .segments
            .iter()
            .all(|segment| [[0, 4], [1, 5], [2, 3]].contains(segment)),
        "{:?}",
        conformity.segments
    );
    Ok(())
}

#[test]
fn a_sphere_and_a_coarse_torus_are_reported_as_the_tetrahedra_have_them()
-> Result<(), AssertionError> {
    check(&watertight(sphere(5, 8, 1.0)))?;
    let conformity = check(&torus(12, 6))?;
    assert!(!conformity.facets.is_empty());
    Ok(())
}

#[test]
#[should_panic(expected = "the points do not begin with the nodes of the surface")]
fn a_triangulation_of_other_points_is_refused() {
    let moved = surface(
        &[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 2.0],
        ],
        &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    );
    delaunay(&tetrahedron()).unwrap().conformity(&moved);
}

#[test]
#[should_panic(expected = "the points do not begin with the nodes of the surface")]
fn a_triangulation_of_only_some_of_the_nodes_is_refused() {
    let solid = watertight(cuboid([0.0; 3], [1.0; 3]));
    let some: Coordinates<3> = solid.mesh().coordinates().iter().take(5).cloned().collect();
    Delaunay::try_from(some).unwrap().conformity(&solid);
}

pub(super) fn unused_nodes(delaunay: &Delaunay<3>) -> usize {
    let used: BTreeSet<usize> = (0..delaunay.elements)
        .flat_map(|element| delaunay.nodes(element).to_vec())
        .collect();
    delaunay.points().len() - used.len()
}

type Body = (Vec<[f64; 3]>, Vec<[usize; 3]>);

fn flattened(
    random: &mut Lcg,
    [stacks, slices]: [usize; 2],
    [flat, lift, wobble, tilt]: [f64; 4],
) -> Result<Body, AssertionError> {
    let sphere = Watertight::try_from(sphere(stacks, slices, 1.0))?;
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

pub(super) fn stacked(seed: u64) -> Result<Watertight, AssertionError> {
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
    Ok(Tessellation::from((faces, coordinates)).try_into()?)
}
