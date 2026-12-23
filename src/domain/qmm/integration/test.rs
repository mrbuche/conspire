use super::super::test::{basis, cube, quadrilateral, square, within};
use crate::{
    domain::qmm::Basis,
    geometry::mesh::Mesh,
    math::{Quantity, Scalar, assert::AssertionError},
    units::Area,
};
use core::f64::consts::PI;

fn integrates_constants_and_linear_fields<const D: usize, U>(
    mesh: &Mesh<D>,
    seeds: &[usize],
    weights: &[Quantity<U>],
) -> Result<(), AssertionError> {
    assert!(weights.iter().all(|weight| weight.value() > 0.0));
    let total: Scalar = weights.iter().map(|weight| weight.value()).sum();
    within().eq_within_tols(total, &1.0)?;
    (0..D).try_for_each(|axis| {
        let first: Scalar = seeds
            .iter()
            .zip(weights)
            .map(|(&node, weight)| weight.value() * mesh.coordinates()[node][axis].value())
            .sum();
        within().eq_within_tols(first, &0.5)
    })
}

#[test]
fn weights_integrate_constants_and_linear_fields() -> Result<(), AssertionError> {
    let mesh = square(40);
    let basis = basis(&mesh, 0.2, 2.6, 3);
    integrates_constants_and_linear_fields(&mesh, &basis.seeds, &mesh.integrals(&basis).unwrap())
}

#[test]
fn weights_in_three_dimensions() -> Result<(), AssertionError> {
    let mesh = cube(6);
    let basis = basis(&mesh, 0.4, 2.75, 2);
    integrates_constants_and_linear_fields(&mesh, &basis.seeds, &mesh.integrals(&basis).unwrap())
}

#[test]
fn quadrature_converges_at_second_order() {
    let mesh = square(40);
    let errors: Vec<Scalar> = [0.4, 0.2, 0.1]
        .into_iter()
        .map(|spacing| {
            let basis = basis(&mesh, spacing, 2.6, 1);
            let sum: Scalar = basis
                .seeds
                .iter()
                .zip(mesh.integrals(&basis).unwrap())
                .map(|(&node, weight): (&usize, Quantity<Area>)| {
                    let point = &mesh.coordinates()[node];
                    weight.value() * (PI * point[0].value()).sin() * (PI * point[1].value()).sin()
                })
                .sum();
            (sum - 4.0 / (PI * PI)).abs()
        })
        .collect();
    assert!(errors.windows(2).all(|w| w[0] / w[1] > 2.0), "{errors:?}");
}

#[test]
fn only_simplicial_meshes_have_weights() {
    let basis = Basis {
        seeds: vec![0],
        values: vec![vec![(0, 1.0)]],
    };
    assert_eq!(
        quadrilateral().integrals(&basis).unwrap_err(),
        "integrals require a triangular or tetrahedral mesh"
    );
}

fn cube_and_basis() -> (Mesh<3>, Basis) {
    let mesh = cube(6);
    let basis = basis(&mesh, 0.4, 2.75, 2);
    (mesh, basis)
}

fn total_area(integrals: &[Quantity<Area>]) -> Scalar {
    integrals.iter().map(|integral| integral.value()).sum()
}

#[test]
fn integrals_over_the_whole_surface_add_up_to_its_area() -> Result<(), AssertionError> {
    let (mesh, basis) = cube_and_basis();
    let integrals = mesh.face_integrals(&basis, &mesh.exterior_faces()).unwrap();
    within().eq_within_tols(total_area(&integrals), &6.0)
}

#[test]
fn one_face_of_the_cube() -> Result<(), AssertionError> {
    let (mesh, basis) = cube_and_basis();
    let faces: Vec<Vec<usize>> = mesh
        .exterior_faces()
        .into_iter()
        .filter(|face| {
            face.iter()
                .all(|&node| mesh.coordinates()[node][0].value() < 1e-12)
        })
        .collect();
    assert_eq!(faces.len(), 2 * 6 * 6);
    let integrals = mesh.face_integrals(&basis, &faces).unwrap();
    within().eq_within_tols(total_area(&integrals), &1.0)
}

#[test]
fn only_triangular_faces() {
    let (mesh, basis) = cube_and_basis();
    let error = "surface integrals require triangular faces";
    [vec![0, 1], vec![0, 1, 2, 3]]
        .into_iter()
        .for_each(|face| assert_eq!(mesh.face_integrals(&basis, &[face]).unwrap_err(), error));
}

#[test]
fn face_integrals_over_edges_of_a_linear_reproducing_basis() {
    let mesh = square(8);
    let coordinates = mesh.coordinates();
    let seeds = mesh.sample(Quantity::new(0.3), 3);
    let basis = mesh
        .reproducing_basis(&seeds, Quantity::new(0.8), 1, 1)
        .unwrap();
    let faces: Vec<Vec<usize>> = mesh
        .exterior_faces()
        .into_iter()
        .filter(|face| {
            face.iter()
                .all(|&node| (coordinates[node][0].value() - 1.0).abs() < 1e-12)
        })
        .collect();
    let integrals = mesh.face_integrals(&basis, &faces).unwrap();
    let length: f64 = integrals.iter().map(|integral| integral.value()).sum();
    let moment: f64 = integrals
        .iter()
        .zip(&seeds)
        .map(|(integral, &seed)| integral.value() * coordinates[seed][1].value())
        .sum();
    assert!((length - 1.0).abs() < 1e-9, "{length}");
    assert!((moment - 0.5).abs() < 1e-9, "{moment}");
    assert!(
        mesh.face_integrals(&basis, &[vec![0, 1, 2]]).is_err(),
        "triangles are not edges"
    );
}
