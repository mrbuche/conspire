use super::{Basis, Faces, interior_radius};
use crate::{
    geometry::{
        Coordinate,
        mesh::{Connectivity, Mesh},
    },
    math::{
        FxHashSet, Quantity, Scalar, Tensor,
        assert::{Assert, AssertionError},
    },
    units::Length,
};
use std::collections::HashMap;

fn within() -> Assert {
    Assert {
        abs_tol: 1e-9,
        rel_tol: 1e-9,
        ..Default::default()
    }
}

fn length(value: f64) -> Quantity<Length> {
    Quantity::new(value)
}

fn square(n: usize, slit: bool) -> Mesh<2> {
    let h = 1.0 / n as f64;
    let mut duplicate = HashMap::new();
    let mut points: Vec<[f64; 2]> = (0..=n)
        .flat_map(|j| (0..=n).map(move |i| [i as f64 * h, j as f64 * h]))
        .collect();
    if slit {
        (n / 2 + 1..=n).for_each(|i| {
            duplicate.insert(i, points.len());
            points.push([i as f64 * h, 0.5]);
        })
    }
    let corner = |i: usize, j: usize, upper: bool| {
        if upper && j == n / 2 {
            duplicate.get(&i).copied().unwrap_or(j * (n + 1) + i)
        } else {
            j * (n + 1) + i
        }
    };
    let triangles: Vec<[usize; 3]> = (0..n)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .flat_map(|(i, j)| {
            let upper = j >= n / 2;
            let [a, b, c, d] = [
                corner(i, j, upper),
                corner(i + 1, j, upper),
                corner(i + 1, j + 1, upper),
                corner(i, j + 1, upper),
            ];
            [[a, b, c], [a, c, d]]
        })
        .collect();
    let coordinates = points.iter().map(|&p| Coordinate::from(p)).collect();
    (
        vec![Connectivity::Triangular(triangles.into())],
        coordinates,
    )
        .into()
}

fn nearest(mesh: &Mesh<2>, target: [f64; 2]) -> usize {
    let target = Coordinate::from(target);
    let from_target = |node: usize| (&mesh.coordinates()[node] - &target).norm().value();
    (0..mesh.number_of_nodes())
        .min_by(|&a, &b| from_target(a).total_cmp(&from_target(b)))
        .unwrap()
}

fn assert_reproduces<const D: usize>(
    mesh: &Mesh<D>,
    basis: &Basis,
    degree: usize,
) -> Result<(), AssertionError> {
    let mut nodes = HashMap::<usize, Vec<(usize, Scalar)>>::new();
    basis
        .seeds
        .iter()
        .zip(&basis.values)
        .for_each(|(&seed, values)| {
            values
                .iter()
                .for_each(|&(node, value)| nodes.entry(node).or_default().push((seed, value)))
        });
    assert!(!nodes.is_empty());
    let coordinates = mesh.coordinates();
    nodes.into_iter().try_for_each(|(node, entries)| {
        let point = &coordinates[node];
        let total: Scalar = entries.iter().map(|&(_, value)| value).sum();
        within().eq_within_tols(total, &1.0)?;
        if degree >= 1 {
            let first: Coordinate<D> = entries
                .iter()
                .map(|&(seed, value)| &coordinates[seed] * value)
                .sum();
            within().eq_within_tols(&first, point)?;
        }
        if degree >= 2 {
            let second: Scalar = entries
                .iter()
                .map(|&(seed, value)| value * coordinates[seed][0].value().powi(2))
                .sum();
            within().eq_within_tols(second, &point[0].value().powi(2))?;
        }
        Ok(())
    })
}

#[test]
fn reproduces_on_a_square() -> Result<(), AssertionError> {
    let mesh = square(40, false);
    let h = 0.2;
    let seeds = mesh.sample(length(h), 3);
    let linear = mesh
        .reproducing_basis(&seeds, length(2.6 * h), 1, 1)
        .unwrap();
    assert_reproduces(&mesh, &linear, 1)?;
    let quadratic = mesh
        .reproducing_basis(&seeds, length(3.2 * h), 2, 1)
        .unwrap();
    assert_reproduces(&mesh, &quadratic, 2)
}

#[test]
fn covers_every_node_and_stays_in_the_patch() {
    let mesh = square(40, false);
    let seeds = mesh.sample(length(0.2), 5);
    let radius = length(0.2 * 2.6);
    let basis = mesh.reproducing_basis(&seeds, radius, 1, 1).unwrap();
    let patches = mesh.patches(&seeds, radius);
    let mut covered = FxHashSet::default();
    patches
        .iter()
        .zip(&basis.values)
        .for_each(|(patch, values)| {
            values.iter().for_each(|&(node, _)| {
                assert!(patch.nodes.contains(&node), "value outside the patch");
                covered.insert(node);
            })
        });
    assert_eq!(covered.len(), mesh.number_of_nodes());
}

#[test]
fn slit_is_respected() -> Result<(), AssertionError> {
    let mesh = square(40, true);
    let h = 0.15;
    let seeds = mesh.sample(length(h), 2);
    let basis = mesh
        .reproducing_basis(&seeds, length(2.8 * h), 1, 1)
        .unwrap();
    assert_reproduces(&mesh, &basis, 1)?;
    let reach = length(2.8 * h);
    let tip = Coordinate::from([0.5, 0.5]);
    let slit = length(0.5);
    let duplicates = 41 * 41;
    let coordinates = mesh.coordinates();
    let below: Vec<_> = seeds
        .iter()
        .zip(&basis.values)
        .filter(|&(&seed, _)| {
            let point = &coordinates[seed];
            point[1] < slit && point[0] > tip[0] && (point - &tip).norm() > reach
        })
        .collect();
    assert!(!below.is_empty(), "no seed was checked");
    below.iter().for_each(|(_, values)| {
        assert!(
            values
                .iter()
                .all(|&(node, _)| node < duplicates && coordinates[node][1] <= length(0.5 + 1e-12)),
            "a seed below the slit reaches above it"
        )
    });
    Ok(())
}

#[test]
fn interior_radius_ignores_the_domain_boundary() {
    let mesh = square(40, false);
    let exterior: FxHashSet<Vec<usize>> = mesh
        .exterior_faces()
        .into_iter()
        .map(|mut face| {
            face.sort_unstable();
            face
        })
        .collect();
    let elements: Vec<_> = mesh
        .iter()
        .flat_map(|block| block.iter().map(move |element| (block, element)))
        .collect();
    let faces = Faces::new(&elements, &exterior);
    let radius = length(0.3);
    let radius_at = |target: [f64; 2]| {
        let seed = nearest(&mesh, target);
        let patch = mesh.patch(seed, radius);
        let distances = mesh
            .simplices()
            .unwrap()
            .geodesic_distances_among(seed, &patch.elements)
            .unwrap();
        interior_radius(
            &faces,
            &mut vec![0; faces.nodes.len()],
            &patch,
            &distances,
            radius,
        )
    };
    let interior = radius_at([0.5, 0.5]);
    assert!(interior > radius * 0.8 && interior <= radius, "{interior}");
    let near_edge = radius_at([0.1, 0.5]);
    assert!(
        near_edge > radius * 0.8,
        "the domain boundary shrank the radius to {near_edge}"
    );
}

#[test]
fn vanishes_where_the_patch_is_cut() {
    let mesh = square(40, false);
    let seeds = mesh.sample(length(0.2), 4);
    let radius = length(0.2 * 2.6);
    let basis = mesh.reproducing_basis(&seeds, radius, 1, 1).unwrap();
    let patches = mesh.patches(&seeds, radius);
    let boundary: FxHashSet<usize> = mesh.exterior_faces().into_iter().flatten().collect();
    let mut checked = 0;
    patches
        .iter()
        .zip(&basis.values)
        .for_each(|(patch, values)| {
            patch
                .nodes
                .iter()
                .filter(|&&node| {
                    !boundary.contains(&node)
                        && mesh.node_node_connectivity()[node]
                            .iter()
                            .any(|next| !patch.nodes.contains(next))
                })
                .for_each(|&node| {
                    checked += 1;
                    assert!(
                        values.iter().all(|&(n, _)| n != node),
                        "a basis function is nonzero on the cut edge of its patch"
                    );
                })
        });
    assert!(checked > 0);
}

#[test]
fn errors() {
    let mesh = square(20, false);
    let far = mesh.sample(length(0.5), 1);
    assert_eq!(
        mesh.reproducing_basis(&far, length(0.1), 1, 1).unwrap_err(),
        "seeds do not cover the mesh"
    );
    let seeds = mesh.sample(length(0.2), 1);
    assert_eq!(
        mesh.reproducing_basis(&seeds, length(0.21), 1, 1)
            .unwrap_err(),
        "seeds do not cover the mesh"
    );
    assert!(
        mesh.reproducing_basis(&seeds, length(10.0), 12, 1).is_err(),
        "an impossible degree must be an error"
    );
}

#[test]
fn threads_give_the_same_basis() {
    [(false, 0.2, 2.6, 4), (true, 0.15, 2.8, 2)]
        .into_iter()
        .for_each(|(slit, spacing, reach, seed)| {
            let mesh = square(40, slit);
            let seeds = mesh.sample(length(spacing), seed);
            let radius = length(spacing * reach);
            let serial = mesh.reproducing_basis(&seeds, radius, 1, 1).unwrap();
            [1, 2, 3, usize::MAX].into_iter().for_each(|threads| {
                assert_eq!(
                    mesh.reproducing_basis(&seeds, radius, 1, threads).unwrap(),
                    serial,
                    "{threads} threads, slit {slit}"
                );
            })
        });
}

#[test]
fn threads_report_the_same_errors() {
    let mesh = square(20, false);
    let far = mesh.sample(length(0.5), 1);
    assert_eq!(
        mesh.reproducing_basis(&far, length(0.1), 1, usize::MAX)
            .unwrap_err(),
        "seeds do not cover the mesh"
    );
}
