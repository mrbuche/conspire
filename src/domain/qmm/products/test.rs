use super::{
    super::test::{basis, cube, quadrilateral, square, within},
    InnerProducts,
};
use crate::{
    domain::qmm::Basis,
    math::{Scalar, assert::AssertionError},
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
