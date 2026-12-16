use super::{
    super::{
        super::{Delaunay, Predicates},
        Boundary, Constraints,
        shells::{FACES, Shell},
        test::{bent, delaunay, schonhardt, surface, torus, turned},
    },
    rotated,
};
use crate::math::assert::AssertionError;
use crate::units::Angle;
use crate::{
    geometry::{Coordinate, Coordinates, mesh::Watertight, predicates::test::Lcg},
    hash::{FxHashMap, FxHashSet},
    math::{CrossProduct, Tensor},
};
use core::{array::from_fn, cmp::Ordering};

fn sorted<const N: usize>(mut nodes: [usize; N]) -> [usize; N] {
    nodes.sort_unstable();
    nodes
}

fn lattice(side: usize) -> Result<(Delaunay<3>, Vec<[i128; 3]>), AssertionError> {
    let integers: Vec<[i128; 3]> = (0..side * side * side)
        .map(|node| [node / side / side, node / side % side, node % side].map(|x| x as i128))
        .collect();
    let points: Vec<Coordinate<3>> = integers
        .iter()
        .map(|point| point.map(|x| x as f64).into())
        .collect();
    Ok((Coordinates::from(points).try_into()?, integers))
}

fn minus(a: [i128; 3], b: [i128; 3]) -> [i128; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn six_volumes([a, b, c, d]: [[i128; 3]; 4]) -> i128 {
    let [u, v, w] = [minus(a, d), minus(b, d), minus(c, d)];
    u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
}

fn cuts(points: &[[i128; 3]], element: [usize; 4], triangle: [usize; 3]) -> bool {
    let tetrahedron = element.map(|node| points[node]);
    let turn = six_volumes(tetrahedron).signum();
    let mut bounds = vec![[0, 1, 0], [0, 0, 1], [1, -1, -1]];
    (0..4).for_each(|slot| {
        let values = triangle.map(|node| {
            let mut corners = tetrahedron;
            corners[slot] = points[node];
            turn * six_volumes(corners)
        });
        bounds.push([values[0], values[1] - values[0], values[2] - values[0]])
    });
    let shared: Vec<usize> = (0..3)
        .filter(|&corner| element.contains(&triangle[corner]))
        .collect();
    (0..bounds.len()).any(|i| {
        (i + 1..bounds.len()).any(|j| {
            let ([c, s, t], [d, u, v]) = (bounds[i], bounds[j]);
            let mut over = s * v - t * u;
            if over == 0 {
                return false;
            }
            let (mut x, mut y) = (t * d - v * c, u * c - s * d);
            if over < 0 {
                (x, y, over) = (-x, -y, -over);
            }
            let feasible = bounds
                .iter()
                .all(|&[c, s, t]| c * over + s * x + t * y >= 0);
            let weights = [over - x - y, x, y];
            feasible && (0..3).any(|corner| weights[corner] != 0 && !shared.contains(&corner))
        })
    })
}

#[test]
fn a_triangle_cuts_a_tetrahedron_where_integer_arithmetic_says_so() -> Result<(), AssertionError> {
    let (delaunay, points) = lattice(3)?;
    let mut random = Lcg(1);
    let mut pick = |count: usize| (random.bits() % count as u64) as usize;
    let (mut tried, mut cutting, mut touching) = (0, 0, 0);
    while tried < 20_000 {
        let pool: [usize; 6] = from_fn(|_| pick(points.len()));
        let element: [usize; 4] = from_fn(|_| pool[pick(6)]);
        let triangle: [usize; 3] = from_fn(|_| pool[pick(6)]);
        let corners = element.map(|node| points[node]);
        let [a, b, c] = triangle.map(|node| points[node]);
        let [u, v] = [minus(b, a), minus(c, a)];
        let flat =
            u[1] * v[2] == u[2] * v[1] && u[2] * v[0] == u[0] * v[2] && u[0] * v[1] == u[1] * v[0];
        if six_volumes(corners) == 0 || flat {
            continue;
        }
        let mut element = element;
        if delaunay.turn(element) == Ordering::Less {
            element.swap(0, 1);
        }
        let expected = cuts(&points, element, triangle);
        assert_eq!(
            delaunay.cuts(element, triangle),
            expected,
            "{element:?} {triangle:?}"
        );
        tried += 1;
        cutting += usize::from(expected);
        touching += usize::from(!expected && triangle.iter().any(|node| element.contains(node)));
    }
    assert!(cutting > 1000 && touching > 1000);
    Ok(())
}

fn hull(delaunay: &Delaunay<3>) -> Shell {
    let mut faces = Vec::new();
    (0..delaunay.elements).for_each(|element| {
        FACES.iter().enumerate().for_each(|(slot, face)| {
            if delaunay.neighbors(element)[slot] >= delaunay.elements {
                faces.push(face.map(|other| delaunay.nodes(element)[other]))
            }
        })
    });
    Shell {
        faces,
        nodes: (0..delaunay.points().len()).collect(),
    }
}

#[test]
fn a_hull_is_filled_with_the_delaunay_tetrahedra() -> Result<(), AssertionError> {
    let mut random = Lcg(2);
    let scattered: Vec<Coordinate<3>> = (0..40)
        .map(|_| [random.unit(), random.unit(), random.unit()].into())
        .collect();
    let scattered = Delaunay::try_from(Coordinates::from(scattered))?;
    for delaunay in [scattered, lattice(3)?.0].iter() {
        let mut expected: Vec<[usize; 4]> = (0..delaunay.number_of_elements())
            .map(|element| sorted(delaunay.element(element)))
            .collect();
        expected.sort_unstable();
        let mut found: Vec<[usize; 4]> = delaunay
            .wrap(&hull(delaunay))
            .ok_or("the hull is not filled")?
            .into_iter()
            .map(sorted)
            .collect();
        found.sort_unstable();
        assert_eq!(found, expected);
    }
    Ok(())
}

#[test]
fn a_twisted_prism_cannot_be_filled() -> Result<(), AssertionError> {
    let solid = schonhardt();
    let delaunay = delaunay(&solid)?;
    let shell = Shell {
        faces: solid.faces().to_vec(),
        nodes: (0..6).collect(),
    };
    assert!(volume(&delaunay, &shell.faces) > 0.0);
    assert_eq!(delaunay.wrap(&shell), None);
    Ok(())
}

fn volume(delaunay: &Delaunay<3>, faces: &[[usize; 3]]) -> f64 {
    let origin = &delaunay.points()[faces[0][0]];
    faces
        .iter()
        .map(|face| {
            let [a, b, c] = face.map(|node| &delaunay.points()[node] - origin);
            (&a * b.cross(c)).value()
        })
        .sum()
}

fn check_fill(delaunay: &Delaunay<3>, shell: &Shell) -> Result<(), AssertionError> {
    let elements = delaunay.wrap(shell).ok_or("the shell is not filled")?;
    let mut faces = FxHashMap::<[usize; 3], [usize; 4]>::default();
    let mut total = 0.0;
    elements.iter().for_each(|&element| {
        assert_eq!(delaunay.turn(element), Ordering::Greater);
        let own = FACES.map(|slots| slots.map(|slot| element[slot]));
        total += volume(delaunay, &own);
        own.iter()
            .for_each(|&face| assert!(faces.insert(rotated(face), element).is_none()))
    });
    let whole = volume(delaunay, &shell.faces);
    assert!((total - whole).abs() < 1e-9 * whole, "{total} {whole}");
    let boundary: FxHashSet<[usize; 3]> = shell.faces.iter().map(|&face| rotated(face)).collect();
    assert!(boundary.iter().all(|face| faces.contains_key(face)));
    for (&[a, b, c], element) in faces.iter() {
        if !boundary.contains(&[a, b, c]) {
            let other = faces[&rotated([a, c, b])];
            let apex = other
                .into_iter()
                .find(|node| ![a, b, c].contains(node))
                .ok_or("a face has no apex")?;
            let nodes = [element[0], element[1], element[2], element[3], apex];
            assert_eq!(
                delaunay.ball_nodes(|slot| (nodes[slot], &delaunay.points()[nodes[slot]])),
                Ordering::Less,
                "{apex} is in the sphere of {element:?}"
            )
        }
    }
    Ok(())
}

fn filled(delaunay: &Delaunay<3>, solid: &Watertight) -> Result<usize, AssertionError> {
    let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
    let splits = delaunay.splits_by_segment();
    let walls: FxHashSet<[usize; 3]> = constraints
        .facets
        .iter()
        .flat_map(|facet| delaunay.facet_triangles(facet, &splits))
        .map(sorted)
        .collect();
    let mut shells = 0;
    for part in delaunay.crossed(&constraints).iter() {
        for shell in delaunay.shells(part, &walls).iter() {
            shells += 1;
            check_fill(delaunay, shell)?;
        }
    }

    Ok(shells)
}

fn scattered(seed: u64) -> Result<(Watertight, Delaunay<3>), AssertionError> {
    let solid = surface(
        &[
            [0.0, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [0.0, 8.0, 0.0],
            [2.0, 2.0, 6.0],
        ],
        &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
    );
    let mut triangulation = delaunay(&solid)?;
    let mut random = Lcg(seed);
    for _ in 0..40 {
        let point = [
            1.0 + 3.0 * random.unit(),
            1.0 + 3.0 * random.unit(),
            random.unit() - 0.5,
        ];
        triangulation.insert(point.into())?;
    }

    Ok((solid, triangulation))
}

#[test]
fn the_shells_of_a_face_blocked_in_many_places_are_filled() -> Result<(), AssertionError> {
    for seed in 1..6 {
        let (solid, triangulation) = scattered(seed)?;
        assert!(filled(&triangulation, &solid)? > 0);
    }
    Ok(())
}

#[test]
fn the_shells_of_surfaces_whose_segments_are_split_are_filled() -> Result<(), AssertionError> {
    let mut shells = 0;
    for solid in [schonhardt(), torus(7, 4)] {
        let mut triangulation = delaunay(&solid)?;
        triangulation.conform(&solid, Boundary::Exact, 10_000)?;
        shells += filled(&triangulation, &solid)?;
    }
    assert!(shells > 0);
    Ok(())
}

fn slit() -> Watertight {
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
    let points: Vec<[f64; 3]> = [0.0, 1.5]
        .iter()
        .flat_map(|&z| outline.iter().map(move |&[x, y]| [x, y, z]))
        .collect();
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

fn filled_whole(solid: &Watertight) -> Result<bool, AssertionError> {
    let mut delaunay = delaunay(solid)?;
    let report = delaunay.conform(solid, Boundary::Exact, 10_000)?;
    assert!(report.unrecovered.is_empty());
    let splits = delaunay.splits_by_segment();
    let shell = Shell {
        faces: Constraints::of(solid.faces(), solid.mesh().coordinates())
            .facets
            .iter()
            .flat_map(|facet| delaunay.facet_triangles(facet, &splits))
            .collect(),
        nodes: (0..delaunay.points().len()).collect(),
    };
    assert!(volume(&delaunay, &shell.faces) > 0.0);
    check_fill(&delaunay, &shell)?;
    Ok(!delaunay.conformity(solid).is_conforming())
}

#[test]
fn a_surface_whose_segments_are_split_is_filled_from_its_triangles() -> Result<(), AssertionError> {
    let mut missing = 0;
    for solid in [
        schonhardt(),
        bent(),
        torus(7, 4),
        slit(),
        turned(&bent(), Angle::radians(0.37)),
    ] {
        missing += usize::from(filled_whole(&solid)?);
    }
    assert!(missing > 0);
    Ok(())
}
