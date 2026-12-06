use super::neighbors;
use crate::domain::sph::test::{cloud, cloud_in};
use crate::{
    math::{
        Quantity, Scalar, Tensor,
        assert::{Assert, AssertionError},
    },
    mechanics::ReferenceCoordinate,
    units::Length,
};

fn radius(value: Scalar) -> Quantity<Length> {
    Quantity::new(value)
}

fn brute_force(coordinates: &[ReferenceCoordinate], support: Quantity<Length>) -> Vec<Vec<usize>> {
    coordinates
        .iter()
        .enumerate()
        .map(|(particle, coordinate)| {
            coordinates
                .iter()
                .enumerate()
                .filter(|&(other, point)| {
                    other != particle && (point - coordinate).norm() < support
                })
                .map(|(other, _)| other)
                .collect()
        })
        .collect()
}

#[test]
fn the_search_finds_what_every_pair_finds() {
    let coordinates = cloud(400);
    [0.05, 0.2, 0.5, 1.5].iter().for_each(|&support| {
        assert_eq!(
            neighbors(&coordinates, radius(support)),
            brute_force(&coordinates, radius(support))
        )
    })
}

#[test]
fn the_search_finds_some_neighbors_and_not_all() {
    let found = neighbors(&cloud(400), radius(0.3));
    let total: usize = found.iter().map(Vec::len).sum();
    assert!(total > 0 && total < 400 * 399)
}

#[test]
fn a_particle_is_not_its_own_neighbor() {
    neighbors(&cloud(100), radius(2.0))
        .iter()
        .enumerate()
        .for_each(|(particle, found)| assert!(!found.contains(&particle)))
}

#[test]
fn the_neighbors_are_symmetric() {
    let found = neighbors(&cloud(200), radius(0.4));
    found.iter().enumerate().for_each(|(particle, others)| {
        others
            .iter()
            .for_each(|&other| assert!(found[other].contains(&particle)))
    })
}

#[test]
fn the_neighbors_are_in_the_order_of_the_particles() {
    neighbors(&cloud(200), radius(0.4))
        .iter()
        .for_each(|found| assert!(found.windows(2).all(|pair| pair[0] < pair[1])))
}

#[test]
fn a_particle_at_the_support_radius_is_not_a_neighbor() {
    let coordinates = [
        ReferenceCoordinate::from([0.0, 0.0, 0.0]),
        ReferenceCoordinate::from([0.5, 0.0, 0.0]),
        ReferenceCoordinate::from([0.0, 0.25, 0.0]),
    ];
    assert_eq!(
        neighbors(&coordinates, radius(0.5)),
        vec![vec![2], vec![], vec![0]]
    )
}

#[test]
fn neighbors_are_found_across_the_origin() {
    let coordinates = [
        ReferenceCoordinate::from([-0.01, -0.01, -0.01]),
        ReferenceCoordinate::from([0.01, 0.01, 0.01]),
        ReferenceCoordinate::from([-1.51, 0.0, 0.0]),
    ];
    assert_eq!(
        neighbors(&coordinates, radius(0.1)),
        vec![vec![1], vec![0], vec![]]
    )
}

#[test]
fn particles_at_the_same_place_are_neighbors() {
    let coordinates = [0, 1, 2].map(|_| ReferenceCoordinate::from([0.3, 0.3, 0.3]));
    assert_eq!(
        neighbors(&coordinates, radius(0.1)),
        vec![vec![1, 2], vec![0, 2], vec![0, 1]]
    )
}

#[test]
fn there_are_no_neighbors_of_no_particles_or_of_one() {
    assert!(neighbors::<3>(&[], radius(1.0)).is_empty());
    assert_eq!(
        neighbors(&[ReferenceCoordinate::from([0.0, 0.0, 0.0])], radius(1.0)),
        vec![Vec::<usize>::new()]
    )
}

#[test]
fn a_lattice_has_the_neighbors_that_its_spacing_gives() -> Result<(), AssertionError> {
    let side = 7;
    let coordinates: Vec<ReferenceCoordinate> = (0..side * side * side)
        .map(|index| {
            [
                (index % side) as Scalar,
                (index / side % side) as Scalar,
                (index / (side * side)) as Scalar,
            ]
            .into()
        })
        .collect();
    let found = neighbors(&coordinates, radius(1.5));
    let middle = side * side * 3 + side * 3 + 3;
    Assert::eq(found[middle].len() as Scalar, 18.0)?;
    Assert::eq(found[0].len() as Scalar, 3.0 + 3.0)
}

fn brute_force_in<const D: usize>(
    coordinates: &[ReferenceCoordinate<D>],
    support: Quantity<Length>,
) -> Vec<Vec<usize>> {
    coordinates
        .iter()
        .enumerate()
        .map(|(particle, coordinate)| {
            (0..coordinates.len())
                .filter(|&other| {
                    other != particle && (&coordinates[other] - coordinate).norm() < support
                })
                .collect()
        })
        .collect()
}

fn the_search_finds_what_every_pair_finds_in<const D: usize>(number: usize) {
    let coordinates = cloud_in::<D>(number);
    [0.05, 0.2, 0.5, 1.5].iter().for_each(|&support| {
        assert_eq!(
            neighbors(&coordinates, radius(support)),
            brute_force_in(&coordinates, radius(support))
        )
    })
}

#[test]
fn the_search_finds_what_every_pair_finds_in_one_dimension() {
    the_search_finds_what_every_pair_finds_in::<1>(100)
}

#[test]
fn the_search_finds_what_every_pair_finds_in_two_dimensions() {
    the_search_finds_what_every_pair_finds_in::<2>(300)
}

#[test]
fn the_search_finds_some_neighbors_and_not_all_in_two_dimensions() {
    let found = neighbors(&cloud_in::<2>(300), radius(0.3));
    let total: usize = found.iter().map(Vec::len).sum();
    assert!(total > 0 && total < 300 * 299)
}
