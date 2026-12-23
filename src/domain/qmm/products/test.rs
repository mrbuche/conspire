use super::{
    super::test::{basis, cube, quadrilateral, square, within},
    InnerProducts,
};
use crate::{
    domain::qmm::{Basis, Discretization, Support},
    geometry::mesh::Mesh,
    math::{Quantity, Scalar, Tensor, assert::AssertionError},
};

fn total<U>(products: &InnerProducts<U>) -> Scalar {
    products
        .iter()
        .flatten()
        .map(|(_, product)| product.value())
        .sum()
}

#[test]
fn rows_sum_to_the_integral_of_each_function() -> Result<(), AssertionError> {
    let mesh = cube(6);
    let basis = basis(&mesh, 0.4, 2.75, 2);
    let products = mesh.inner_products(&basis).unwrap();
    let integrals = mesh.integrals(&basis).unwrap();
    within().eq_within_tols(total(&products), &1.0)?;
    products
        .iter()
        .zip(&integrals)
        .try_for_each(|(row, integral)| {
            let sum: Scalar = row.iter().map(|(_, product)| product.value()).sum();
            within().eq_within_tols(sum, &integral.value())
        })
}

#[test]
fn products_are_symmetric_and_sorted() -> Result<(), AssertionError> {
    let mesh = cube(6);
    let products = mesh.inner_products(&basis(&mesh, 0.4, 2.75, 2)).unwrap();
    products.iter().enumerate().try_for_each(|(i, row)| {
        assert!(row.windows(2).all(|pair| pair[0].0 < pair[1].0));
        row.iter().try_for_each(|&(j, product)| {
            let (_, transpose) = products[j]
                .iter()
                .find(|&&(k, _)| k == i)
                .expect("symmetric pattern");
            within().eq_within_tols(product, transpose)
        })
    })
}

#[test]
fn a_function_has_a_positive_self_product() {
    let mesh = cube(6);
    let products = mesh.inner_products(&basis(&mesh, 0.4, 2.75, 2)).unwrap();
    products.iter().enumerate().for_each(|(i, row)| {
        let (_, own) = row.iter().find(|&&(j, _)| j == i).unwrap();
        assert!(own.value() > 0.0);
    });
}

#[test]
fn products_in_two_dimensions() -> Result<(), AssertionError> {
    let mesh = square(40);
    let products = mesh.inner_products(&basis(&mesh, 0.2, 2.6, 3)).unwrap();
    within().eq_within_tols(total(&products), &1.0)
}

#[test]
fn only_simplicial_meshes_have_products() {
    let one = Basis {
        seeds: vec![0],
        values: vec![vec![(0, 1.0)]],
    };
    assert_eq!(
        quadrilateral().inner_products(&one).unwrap_err(),
        "inner products require a triangular or tetrahedral mesh"
    );
}

fn side<const D: usize>(mesh: &Mesh<D>, axis: usize, value: f64) -> Vec<Vec<usize>> {
    mesh.exterior_faces()
        .into_iter()
        .filter(|face| {
            face.iter()
                .all(|&node| (mesh.coordinates()[node][axis].value() - value).abs() < 1e-12)
        })
        .collect()
}

fn check_face_products<U>(
    products: &InnerProducts<U>,
    integrals: &[Quantity<U>],
    positions: &[Scalar],
    measure: Scalar,
) -> Result<(), AssertionError> {
    within().eq_within_tols(total(products), &measure)?;
    let second_moment: Scalar = products
        .iter()
        .enumerate()
        .flat_map(|(i, row)| {
            row.iter()
                .map(move |&(j, ref product)| positions[i] * positions[j] * product.value())
        })
        .sum();
    within().eq_within_tols(second_moment, &(measure / 3.0))?;
    products
        .iter()
        .zip(integrals)
        .enumerate()
        .try_for_each(|(i, (row, integral))| {
            let sum: Scalar = row.iter().map(|(_, product)| product.value()).sum();
            within().eq_within_tols(sum, &integral.value())?;
            row.iter().try_for_each(|(j, product)| {
                let (_, transpose) = products[*j]
                    .iter()
                    .find(|&&(k, _)| k == i)
                    .expect("symmetric pattern");
                within().eq_within_tols(product.value(), &transpose.value())
            })
        })
}

#[test]
fn products_over_triangles_of_faces() -> Result<(), AssertionError> {
    let mesh = cube(8);
    let seeds = mesh.sample(Quantity::new(0.4), 3);
    let basis = mesh
        .reproducing_basis(&seeds, Quantity::new(1.04), 1, 1)
        .unwrap();
    let faces = side(&mesh, 0, 1.0);
    let positions: Vec<Scalar> = seeds
        .iter()
        .map(|&seed| mesh.coordinates()[seed][1].value())
        .collect();
    check_face_products(
        &mesh.face_inner_products(&basis, &faces).unwrap(),
        &mesh.face_integrals(&basis, &faces).unwrap(),
        &positions,
        1.0,
    )
}

#[test]
fn products_over_edges() -> Result<(), AssertionError> {
    let mesh = square(16);
    let seeds = mesh.sample(Quantity::new(0.3), 3);
    let basis = mesh
        .reproducing_basis(&seeds, Quantity::new(0.78), 1, 1)
        .unwrap();
    let faces = side(&mesh, 0, 1.0);
    let positions: Vec<Scalar> = seeds
        .iter()
        .map(|&seed| mesh.coordinates()[seed][1].value())
        .collect();
    check_face_products(
        &mesh.face_inner_products(&basis, &faces).unwrap(),
        &mesh.face_integrals(&basis, &faces).unwrap(),
        &positions,
        1.0,
    )
}

#[test]
fn face_products_require_faces_of_the_dimension() {
    let one = Basis {
        seeds: vec![0],
        values: vec![vec![(0, 1.0)]],
    };
    assert_eq!(
        cube(1)
            .face_inner_products(&one, &[vec![0, 1]])
            .unwrap_err(),
        "face integrals require triangular faces"
    );
    assert_eq!(
        square(1)
            .face_inner_products(&one, &[vec![0, 1, 2]])
            .unwrap_err(),
        "face integrals require faces that are edges"
    );
}

#[test]
fn face_products_pair_functions_that_share_a_quadrature_point() {
    let mesh = cube(8);
    let support = |spacing, reach| Support {
        spacing: Quantity::new(spacing),
        reach,
    };
    let discretization =
        Discretization::new(&mesh, support(0.4, 2.6), support(0.2, 3.6), 3, 1).unwrap();
    let seeds = mesh.sample(Quantity::new(0.4), 3);
    let approximation = mesh
        .reproducing_basis(&seeds, Quantity::new(0.4 * 2.6), 1, 1)
        .unwrap();
    let products = mesh
        .face_inner_products(&approximation, &mesh.exterior_faces())
        .unwrap();
    assert_eq!(products.len(), discretization.coordinates().len());
    let (points, _) = discretization.into_parts();
    products.iter().enumerate().for_each(|(i, row)| {
        row.iter().for_each(|&(j, _)| {
            assert!(
                points.iter().any(|point| {
                    point.neighbors().contains(&i) && point.neighbors().contains(&j)
                }),
                "functions {i} and {j} are not coupled"
            )
        })
    })
}
