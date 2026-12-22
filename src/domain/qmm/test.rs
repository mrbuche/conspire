use crate::{
    domain::qmm::Basis,
    geometry::mesh::{Connectivity, Mesh},
    math::{Quantity, Scalar, assert::Assert},
    units::Length,
};

pub(super) fn within() -> Assert {
    Assert {
        abs_tol: 1e-9,
        rel_tol: 1e-9,
        ..Default::default()
    }
}

pub(super) fn length(value: Scalar) -> Quantity<Length> {
    Quantity::new(value)
}

pub(super) fn basis<const D: usize>(
    mesh: &Mesh<D>,
    spacing: Scalar,
    reach: Scalar,
    seed: u64,
) -> Basis {
    let seeds = mesh.sample(length(spacing), seed);
    mesh.reproducing_basis(&seeds, length(reach * spacing), 1, 1)
        .unwrap()
}

pub(super) fn square(n: usize) -> Mesh<2> {
    let h = 1.0 / n as Scalar;
    let node = |i: usize, j: usize| j * (n + 1) + i;
    let coordinates = (0..=n)
        .flat_map(|j| (0..=n).map(move |i| [i as Scalar * h, j as Scalar * h].into()))
        .collect();
    let triangles: Vec<[usize; 3]> = (0..n)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .flat_map(|(i, j)| {
            [
                [node(i, j), node(i + 1, j), node(i + 1, j + 1)],
                [node(i, j), node(i + 1, j + 1), node(i, j + 1)],
            ]
        })
        .collect();
    (
        vec![Connectivity::Triangular(triangles.into())],
        coordinates,
    )
        .into()
}

pub(super) fn cube(n: usize) -> Mesh<3> {
    let h = 1.0 / n as Scalar;
    let node = |i: usize, j: usize, k: usize| (k * (n + 1) + j) * (n + 1) + i;
    let coordinates = (0..=n)
        .flat_map(|k| {
            (0..=n).flat_map(move |j| {
                (0..=n).map(move |i| [i as Scalar * h, j as Scalar * h, k as Scalar * h].into())
            })
        })
        .collect();
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let tetrahedra: Vec<[usize; 4]> = (0..n)
        .flat_map(|k| (0..n).flat_map(move |j| (0..n).map(move |i| [i, j, k])))
        .flat_map(|cell| orders.map(|order| (cell, order)))
        .map(|(cell, order)| {
            let mut corner = cell;
            let mut nodes = [node(corner[0], corner[1], corner[2]); 4];
            order.into_iter().enumerate().for_each(|(step, axis)| {
                corner[axis] += 1;
                nodes[step + 1] = node(corner[0], corner[1], corner[2]);
            });
            nodes
        })
        .collect();
    (
        vec![Connectivity::Tetrahedral(tetrahedra.into())],
        coordinates,
    )
        .into()
}

pub(super) fn quadrilateral() -> Mesh<2> {
    (
        vec![Connectivity::Quadrilateral(vec![[0, 1, 2, 3]].into())],
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].into(),
    )
        .into()
}
