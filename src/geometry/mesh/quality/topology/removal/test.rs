use super::{
    super::{
        dihedral::smallest,
        size::{Bounds, circumradius},
    },
    MAX_RING,
};
use crate::geometry::delaunay::shortest_edge;
use crate::{
    geometry::{
        Coordinates, mesh::quality::topology::adjacency::Tetrahedra, predicates::test::Lcg,
    },
    math::Quantity,
    units::{Angle, Length},
};
use core::{array::from_fn, f64::consts::PI};

struct Ring {
    points: Vec<[f64; 3]>,
    tetrahedra: Vec<[usize; 4]>,
    edge: [usize; 2],
}

fn signed(points: &[[f64; 3]], nodes: [usize; 4]) -> f64 {
    let [a, b, c, d] = nodes.map(|node| points[node]);
    let [u, v, w] = [b, c, d].map(|point| from_fn::<f64, 3, _>(|axis| point[axis] - a[axis]));
    u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
}

fn ring(count: usize, height: f64, spread: f64, random: &mut Lcg) -> Ring {
    let mut points: Vec<[f64; 3]> = (0..count)
        .map(|index| {
            let angle = 2.0 * PI * (index as f64 + 0.4 * (random.unit() - 0.5)) / count as f64;
            let radius = 1.0 + spread * (random.unit() - 0.5);
            [
                radius * angle.cos(),
                radius * angle.sin(),
                spread * 0.3 * (random.unit() - 0.5),
            ]
        })
        .collect();
    points.push([0.0, 0.0, height]);
    points.push([0.0, 0.0, -height]);
    let edge = [count, count + 1];
    let tetrahedra = (0..count)
        .map(|index| {
            let mut nodes = [edge[0], edge[1], index, (index + 1) % count];
            if signed(&points, nodes) < 0.0 {
                nodes.swap(0, 1);
            }
            nodes
        })
        .collect();
    Ring {
        points,
        tetrahedra,
        edge,
    }
}

fn angles(ring: &Ring) -> Vec<Quantity<Angle>> {
    let points = ring.points_of();
    ring.tetrahedra
        .iter()
        .map(|&nodes| smallest(nodes.map(|node| &points[node])))
        .collect()
}

impl Ring {
    fn points_of(&self) -> Coordinates<3> {
        Coordinates::<3>::from(self.points.clone())
    }
    fn worst(&self, angles: &[Quantity<Angle>]) -> usize {
        (0..angles.len())
            .min_by(|&x, &y| angles[x].value().total_cmp(&angles[y].value()))
            .unwrap()
    }
}

fn triangulations(first: usize, last: usize) -> Vec<Vec<[usize; 3]>> {
    if last == first + 1 {
        return vec![vec![]];
    }
    let mut all = Vec::new();
    for middle in first + 1..last {
        for left in triangulations(first, middle) {
            for right in triangulations(middle, last) {
                let mut cut = left.clone();
                cut.extend(right);
                cut.push([first, middle, last]);
                all.push(cut);
            }
        }
    }
    all
}

fn best_by_trying_all(ring: &Ring, limit: f64, ratio: Option<f64>) -> Option<f64> {
    let count = ring.tetrahedra.len();
    let [a, b] = ring.edge;
    let points = &ring.points;
    let coordinates = ring.points_of();
    let turn = signed(points, [a, b, 0, 1]).signum();
    let radius = |nodes: [usize; 4]| circumradius(nodes.map(|node| &coordinates[node])).value();
    let cap = ring
        .tetrahedra
        .iter()
        .map(|&nodes| radius(nodes))
        .filter(|radius| radius.is_finite())
        .fold(limit, f64::max);
    let ratio_of = |nodes: [usize; 4]| {
        let corners = nodes.map(|node| &coordinates[node]);
        circumradius(corners).ratio(shortest_edge(&corners)).value()
    };
    let ratio_cap = ratio.map(|limit| {
        ring.tetrahedra
            .iter()
            .map(|&nodes| ratio_of(nodes))
            .filter(|ratio| ratio.is_finite())
            .fold(limit, f64::max)
    });
    let size: f64 = ring
        .tetrahedra
        .iter()
        .map(|&nodes| signed(points, nodes).abs())
        .sum();
    triangulations(0, count - 1)
        .into_iter()
        .filter_map(|cut| {
            let tetrahedra: Vec<[usize; 4]> = cut
                .iter()
                .flat_map(|&[i, k, j]| [[i, k, j, b], [i, j, k, a]])
                .collect();
            let fits = tetrahedra.iter().all(|&nodes| {
                signed(points, nodes).signum() == turn
                    && radius(nodes).is_finite()
                    && radius(nodes) <= cap
                    && ratio_cap
                        .is_none_or(|cap| ratio_of(nodes).is_finite() && ratio_of(nodes) <= cap)
            });
            let filled: f64 = tetrahedra
                .iter()
                .map(|&nodes| signed(points, nodes).abs())
                .sum();
            (fits && (filled - size).abs() < 1e-9 * size).then(|| {
                tetrahedra
                    .iter()
                    .map(|&nodes| smallest(nodes.map(|node| &coordinates[node])).in_degrees())
                    .fold(f64::INFINITY, f64::min)
            })
        })
        .fold(None, |best: Option<f64>, value| {
            Some(best.map_or(value, |best| best.max(value)))
        })
}

#[test]
fn the_removal_of_an_edge_is_the_best_of_all_the_ways_to_fill_the_space_around_it() {
    let mut random = Lcg(7);
    let (mut removed, mut refused, mut bitten, mut stretched) = (0, 0, 0, 0);
    for case in 0..400 {
        let count = 3 + case % (MAX_RING - 2);
        let ring = ring(
            count,
            0.15 + 2.0 * random.unit(),
            [0.0, 0.5, 1.0, 1.6][case % 4],
            &mut random,
        );
        let mut outcomes = Vec::new();
        for (limit, ratio) in [
            (f64::INFINITY, None),
            (0.0, None),
            (f64::INFINITY, Some(0.0)),
        ] {
            let angles = angles(&ring);
            let worst = ring.worst(&angles);
            let coordinates = ring.points_of();
            let tetrahedra = Tetrahedra::new(ring.tetrahedra.clone()).unwrap();
            let before = angles
                .iter()
                .map(|angle| angle.in_degrees())
                .fold(f64::INFINITY, f64::min);
            let expected =
                best_by_trying_all(&ring, limit, ratio).filter(|&best| best > before + 0.01);
            outcomes.push(expected.map(f64::to_bits));
            let found = tetrahedra.remove_edge(
                &coordinates,
                &angles,
                worst,
                ring.edge,
                Bounds {
                    size: Length::meters(limit),
                    ratio,
                },
            );
            match (found, expected) {
                (None, None) => refused += 1,
                (Some(flip), Some(best)) => {
                    removed += 1;
                    assert_eq!(flip.old.len(), count, "case {case}");
                    assert_eq!(flip.new.len(), 2 * (count - 2), "case {case}");
                    assert!(
                        (flip.gain.in_degrees() - (best - before)).abs() < 1e-7,
                        "case {case}: {} against {}",
                        flip.gain.in_degrees(),
                        best - before
                    );
                    let sign = signed(&ring.points, ring.tetrahedra[0]).signum();
                    assert!(
                        flip.new
                            .iter()
                            .all(|&nodes| signed(&ring.points, nodes).signum() == sign),
                        "case {case}"
                    );
                    let size: f64 = flip
                        .new
                        .iter()
                        .map(|&nodes| signed(&ring.points, nodes).abs())
                        .sum();
                    let old: f64 = ring
                        .tetrahedra
                        .iter()
                        .map(|&nodes| signed(&ring.points, nodes).abs())
                        .sum();
                    assert!((size - old).abs() < 1e-9 * old, "case {case}");
                }
                (found, expected) => panic!(
                    "case {case}, {count} around: found {}, expected {expected:?}",
                    found.is_some()
                ),
            }
        }
        bitten += usize::from(outcomes[0] != outcomes[1]);
        stretched += usize::from(outcomes[0] != outcomes[2]);
    }
    assert!(removed > 50 && refused > 50, "{removed} and {refused}");
    assert!(bitten > 10 && bitten < 200, "{bitten}");
    assert!(stretched > 10 && stretched < 200, "{stretched}");
}

#[test]
fn an_edge_with_more_tetrahedra_around_it_than_the_most_is_not_removed() {
    let mut random = Lcg(3);
    let ring = ring(MAX_RING + 1, 0.2, 0.5, &mut random);
    let angles = angles(&ring);
    let tetrahedra = Tetrahedra::new(ring.tetrahedra.clone()).unwrap();
    let found = tetrahedra.remove_edge(
        &ring.points_of(),
        &angles,
        ring.worst(&angles),
        ring.edge,
        Bounds::size(Length::meters(f64::INFINITY)),
    );
    assert!(found.is_none());
}

#[test]
fn an_edge_is_removed_from_the_worst_tetrahedron_around_it_and_from_no_other() {
    let mut random = Lcg(11);
    let ring = (0..100)
        .map(|_| ring(5, 0.2 + random.unit(), 1.0, &mut random))
        .find(|ring| {
            let before = angles(ring)
                .iter()
                .map(|angle| angle.in_degrees())
                .fold(f64::INFINITY, f64::min);
            best_by_trying_all(ring, f64::INFINITY, None).is_some_and(|best| best > before + 0.01)
        })
        .unwrap();
    let angles = angles(&ring);
    let coordinates = ring.points_of();
    let tetrahedra = Tetrahedra::new(ring.tetrahedra.clone()).unwrap();
    let worst = ring.worst(&angles);
    assert!(
        tetrahedra
            .remove_edge(
                &coordinates,
                &angles,
                worst,
                ring.edge,
                Bounds::size(Length::meters(f64::INFINITY))
            )
            .is_some()
    );
    for other in (0..5).filter(|&other| other != worst) {
        assert!(
            tetrahedra
                .remove_edge(
                    &coordinates,
                    &angles,
                    other,
                    ring.edge,
                    Bounds::size(Length::meters(f64::INFINITY))
                )
                .is_none()
        );
    }
}

#[test]
fn an_edge_on_the_boundary_is_not_removed() {
    let mut random = Lcg(5);
    let ring = ring(4, 0.2, 0.0, &mut random);
    let angles = angles(&ring);
    let tetrahedra = Tetrahedra::new(ring.tetrahedra[..3].to_vec()).unwrap();
    let found = tetrahedra.remove_edge(
        &ring.points_of(),
        &angles,
        0,
        ring.edge,
        Bounds::size(Length::meters(f64::INFINITY)),
    );
    assert!(found.is_none());
}

#[test]
fn the_nodes_around_an_edge_are_in_the_order_of_the_ring() {
    let mut random = Lcg(9);
    let ring = ring(6, 0.5, 0.5, &mut random);
    let tetrahedra = Tetrahedra::new(ring.tetrahedra.clone()).unwrap();
    let around = tetrahedra.ring(2, ring.edge, MAX_RING).unwrap();
    let nodes = tetrahedra.ring_nodes(&around, ring.edge).unwrap();
    assert_eq!(nodes.len(), 6);
    for (index, &slot) in around.iter().enumerate() {
        let (this, next) = (nodes[index], nodes[(index + 1) % 6]);
        let mut others: Vec<usize> = ring.tetrahedra[slot]
            .into_iter()
            .filter(|node| !ring.edge.contains(node))
            .collect();
        others.sort_unstable();
        assert_eq!(others, [this.min(next), this.max(next)]);
    }
}

#[test]
fn an_edge_whose_tetrahedra_fold_back_on_each_other_is_not_removed() {
    let mut random = Lcg(101);
    let mut folded = 0;
    for case in 0..2000 {
        let count = 3 + case % (MAX_RING - 2);
        let mut ring = ring(count, 0.1 + 2.0 * random.unit(), 1.2, &mut random);
        let moved = (random.unit() * count as f64) as usize;
        let angle = 2.0 * PI * random.unit();
        let radius = 0.2 + 1.5 * random.unit();
        ring.points[moved] = [
            radius * angle.cos(),
            radius * angle.sin(),
            random.unit() - 0.5,
        ];
        let points = ring.points.clone();
        ring.tetrahedra.iter_mut().for_each(|nodes| {
            if signed(&points, *nodes) < 0.0 {
                nodes.swap(0, 1);
            }
        });
        let turns: Vec<bool> = (0..count)
            .map(|index| {
                let next = (index + 1) % count;
                signed(&points, [ring.edge[0], ring.edge[1], index, next]) > 0.0
            })
            .collect();
        if turns.iter().all(|&turn| turn == turns[0]) {
            continue;
        }
        folded += 1;
        let angles = angles(&ring);
        let tetrahedra = Tetrahedra::new(ring.tetrahedra.clone()).unwrap();
        let found = tetrahedra.remove_edge(
            &ring.points_of(),
            &angles,
            ring.worst(&angles),
            ring.edge,
            Bounds::size(Length::meters(f64::INFINITY)),
        );
        assert!(found.is_none(), "case {case}");
    }
    assert!(folded > 100, "{folded}");
}
