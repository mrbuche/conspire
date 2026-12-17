use super::super::{
    super::{
        adjacency::Tetrahedra,
        dihedral::smallest as smallest_of,
        size::{Bounds, circumradius},
    },
    Limits,
};
use crate::geometry::delaunay::shortest_edge;
use crate::{
    geometry::{
        Coordinate, Coordinates,
        delaunay::Delaunay,
        mesh::{Connectivity, Mesh},
        predicates::{orient3d, test::Lcg},
    },
    math::{Quantity, Tensor},
    units::{Angle, Length},
};
use core::array::from_fn;

const POINTS: usize = 60;

fn signed(points: &[[f64; 3]], nodes: [usize; 4]) -> f64 {
    let [a, b, c, d] = nodes.map(|node| points[node]);
    let [u, v, w] = [b, c, d].map(|point| from_fn::<f64, 3, _>(|axis| point[axis] - a[axis]));
    u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
}

fn delaunay_mesh(seed: u64) -> Mesh<3> {
    let mut random = Lcg(seed);
    let points: Vec<[f64; 3]> = (0..POINTS).map(|_| from_fn(|_| random.unit())).collect();
    let delaunay = Delaunay::try_from(Coordinates::from(points.clone())).unwrap();
    let tetrahedra: Vec<[usize; 4]> = (0..delaunay.number_of_elements())
        .map(|element| {
            let mut nodes: [usize; 4] = from_fn(|slot| delaunay.element(element)[slot]);
            if signed(&points, nodes) < 0.0 {
                nodes.swap(0, 1);
            }
            nodes
        })
        .collect();
    (
        vec![Connectivity::Tetrahedral(tetrahedra.into())],
        points.into(),
    )
        .into()
}

#[test]
fn an_edge_to_a_new_node_cannot_be_much_shorter_than_those_of_its_cavity() {
    let points = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    .into();
    let tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3]]).unwrap();
    let at = |x: f64| {
        let point = Coordinates::from(vec![[x, 0.0, 0.0]]);
        point[0].clone()
    };
    assert!(!tetrahedra.has_no_short_edge(&points, &[0], &at(0.49), 0.0));
    assert!(tetrahedra.has_no_short_edge(&points, &[0], &at(0.5), 0.0));
    assert!(!tetrahedra.has_no_short_edge(&points, &[0], &at(0.5), 0.26));
    assert!(tetrahedra.has_no_short_edge(&points, &[0], &at(0.5), 0.25));
}

fn best_cavity(
    tetrahedra: &Tetrahedra,
    points: &Coordinates<3>,
    slot: usize,
    point: &Coordinate<3>,
    size_limit: f64,
    ratio: Option<f64>,
) -> Option<(f64, Vec<usize>)> {
    let node = points.len();
    let at = |index: usize| if index == node { point } else { &points[index] };
    let way = tetrahedra.way(points, &[slot]).unwrap();
    let angle = |corners: [usize; 4]| smallest_of(corners.map(at)).in_degrees();
    let shortest = tetrahedra.shortest_edge(points, tetrahedra.slots());
    let mut cavity = vec![slot];
    let mut best: Option<(f64, Vec<usize>)> = None;
    loop {
        let mut faces = Vec::new();
        for &member in &cavity {
            for opposite in 0..4 {
                let across = tetrahedra.neighbor(member, opposite);
                if across.is_some_and(|across| cavity.contains(&across)) {
                    continue;
                }
                let mut corners = tetrahedra.nodes(member);
                corners[opposite] = node;
                let [a, b, c, d] = corners.map(at);
                let value = if orient3d(a, b, c, d) == way {
                    angle(corners)
                } else {
                    f64::NEG_INFINITY
                };
                faces.push((value, corners, across));
            }
        }
        let before = cavity
            .iter()
            .map(|&member| angle(tetrahedra.nodes(member)))
            .fold(f64::INFINITY, f64::min);
        let gain = faces
            .iter()
            .map(|face| face.0)
            .fold(f64::INFINITY, f64::min)
            - before;
        let kept = cavity.iter().all(|&member| {
            tetrahedra
                .nodes(member)
                .iter()
                .all(|node| faces.iter().any(|face| face.1.contains(node)))
        });
        let radius = |corners: [usize; 4]| circumradius(corners.map(at)).value();
        let cap = cavity
            .iter()
            .map(|&member| radius(tetrahedra.nodes(member)))
            .filter(|radius| radius.is_finite())
            .fold(size_limit, f64::max);
        let ratio_of = |corners: [usize; 4]| {
            let corners = corners.map(at);
            circumradius(corners).ratio(shortest_edge(&corners)).value()
        };
        let ratio_cap = ratio.map(|limit| {
            cavity
                .iter()
                .map(|&member| ratio_of(tetrahedra.nodes(member)))
                .filter(|ratio| ratio.is_finite())
                .fold(limit, f64::max)
        });
        if gain > 0.01
            && kept
            && tetrahedra.has_no_short_edge(points, &cavity, point, shortest)
            && faces.iter().all(|face| {
                ratio_cap.is_none_or(|cap| ratio_of(face.1).is_finite() && ratio_of(face.1) <= cap)
            })
            && faces
                .iter()
                .all(|face| radius(face.1).is_finite() && radius(face.1) <= cap)
            && best.as_ref().is_none_or(|best| gain > best.0)
        {
            let mut members = cavity.clone();
            members.sort_unstable();
            best = Some((gain, members));
        }
        let next = faces
            .iter()
            .filter(|face| {
                face.2
                    .is_some_and(|across| tetrahedra.way(points, &[slot, across]) == Some(way))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .and_then(|face| face.2);
        match next {
            Some(across) if cavity.len() < 40 => cavity.push(across),
            _ => return best,
        }
    }
}

#[test]
fn the_cavity_around_a_point_is_the_best_of_those_grown_from_the_tetrahedron() {
    let (mut found, mut under_the_seed, mut bitten, mut stretched) = (0, 0, 0, 0);
    for seed in 1..=3 {
        let mesh = delaunay_mesh(seed);
        let points = mesh.coordinates();
        let tetrahedra = Tetrahedra::from_mesh(&mesh).unwrap();
        let angles: Vec<Quantity<Angle>> = tetrahedra
            .slots()
            .map(|slot| smallest_of(tetrahedra.nodes(slot).map(|node| &points[node])))
            .collect();
        let shortest = tetrahedra.shortest_edge(points, tetrahedra.slots());
        let limits = [
            (f64::INFINITY, None),
            (0.0, None),
            (f64::INFINITY, Some(0.0)),
        ];
        for slot in tetrahedra.slots().step_by(4) {
            let corners = tetrahedra.nodes(slot).map(|node| &points[node]);
            let point = (corners[0] + corners[1] + corners[2] + corners[3]) * 0.25;
            let way = tetrahedra.way(points, &[slot]).unwrap();
            let mut outcomes = Vec::new();
            for (limit, ratio) in limits {
                let expected = best_cavity(&tetrahedra, points, slot, &point, limit, ratio);
                outcomes.push(expected.as_ref().map(|best| best.1.clone()));
                let grown = tetrahedra.grow(
                    points,
                    &angles,
                    slot,
                    point.clone(),
                    way,
                    Limits {
                        shortest,
                        bounds: Bounds {
                            size: Length::meters(limit),
                            ratio,
                        },
                    },
                );
                match (grown, expected) {
                    (None, None) => {}
                    (Some(grown), Some((gain, members))) => {
                        found += 1;
                        let mut old = grown.old.clone();
                        old.sort_unstable();
                        assert_eq!(old, members, "seed {seed}, slot {slot}");
                        assert!((grown.gain.in_degrees() - gain).abs() < 1e-7);
                        let worst = grown
                            .old
                            .iter()
                            .map(|&member| angles[member])
                            .fold(Angle::radians(f64::INFINITY), Quantity::min);
                        under_the_seed += usize::from(worst + grown.gain < angles[slot]);
                    }
                    (grown, expected) => panic!(
                        "seed {seed}, slot {slot}: {} against {}",
                        grown.is_some(),
                        expected.is_some()
                    ),
                }
            }
            bitten += usize::from(outcomes[0] != outcomes[1]);
            stretched += usize::from(outcomes[0] != outcomes[2]);
        }
    }
    assert!(bitten > 3 && bitten < found, "{bitten} of {found}");
    assert!(stretched > 3 && stretched < found, "{stretched} of {found}");
    assert!(
        found > 20 && under_the_seed > 0,
        "{found} and {under_the_seed}"
    );
}
