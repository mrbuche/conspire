use super::{
    super::test::{basis, cube, quadrilateral, square, within},
    GradientVector,
};
use crate::{
    domain::qmm::Basis,
    geometry::mesh::Mesh,
    math::{FxHashSet, Quantity, Scalar, Tensor, assert::AssertionError},
    units::Area,
};
use core::array::from_fn;

fn is_consistent<const D: usize>(
    mesh: &Mesh<D>,
    approximation: &Basis,
    quadrature: &Basis,
) -> Result<(), AssertionError> {
    let gradients = mesh.projected_gradients(approximation, quadrature).unwrap();
    assert_eq!(gradients.values.len(), quadrature.seeds.len());
    let slope: [Scalar; D] = from_fn(|k| 3.0 - 2.5 * k as Scalar);
    let linear = |node: usize| {
        1.0 + mesh.coordinates()[node]
            .iter()
            .zip(&slope)
            .map(|(x, s)| s * x.value())
            .sum::<Scalar>()
    };
    gradients.values.iter().try_for_each(|entries| {
        assert!(!entries.is_empty());
        assert!(entries.windows(2).all(|w| w[0].0 < w[1].0));
        let sum: GradientVector<D> = entries.iter().map(|(_, g)| g.clone()).sum();
        within().eq_within_tols(&sum, &GradientVector::default())?;
        let reproduced: GradientVector<D> = entries
            .iter()
            .map(|(function, g)| g * linear(approximation.seeds[*function]))
            .sum();
        within().eq_within_tols(&reproduced, &GradientVector::from(slope))
    })
}

#[test]
fn consistent_in_two_dimensions() -> Result<(), AssertionError> {
    let mesh = square(40);
    is_consistent(
        &mesh,
        &basis(&mesh, 0.3, 2.6, 3),
        &basis(&mesh, 0.075, 2.6, 5),
    )
}

#[test]
fn consistent_in_three_dimensions() -> Result<(), AssertionError> {
    let mesh = cube(8);
    is_consistent(
        &mesh,
        &basis(&mesh, 0.5, 2.2, 3),
        &basis(&mesh, 0.25, 3.6, 5),
    )
}

#[test]
fn integrate_to_the_gradient_of_each_function() -> Result<(), AssertionError> {
    let mesh = square(40);
    let approximation = basis(&mesh, 0.3, 2.6, 3);
    let quadrature = basis(&mesh, 0.075, 2.6, 5);
    let gradients = mesh
        .projected_gradients(&approximation, &quadrature)
        .unwrap();
    let weights: Vec<Quantity<Area>> = mesh.integrals(&quadrature).unwrap();
    let mut projected = vec![GradientVector::default(); approximation.seeds.len()];
    gradients
        .values
        .iter()
        .zip(&weights)
        .for_each(|(entries, weight)| {
            entries
                .iter()
                .for_each(|(function, g)| projected[*function] += g * weight.value())
        });
    let elements: Vec<usize> = (0..mesh.number_of_elements()).collect();
    let simplices = mesh.simplices_over::<3>(&elements).unwrap();
    let by_node = approximation.by_node(mesh.number_of_nodes());
    let mut direct = vec![GradientVector::default(); approximation.seeds.len()];
    simplices.iter().for_each(|simplex| {
        simplex
            .nodes
            .iter()
            .zip(&simplex.gradients)
            .for_each(|(&node, shape_gradient)| {
                by_node[node].iter().for_each(|&(function, value)| {
                    direct[function] += shape_gradient * (value * simplex.volume)
                })
            })
    });
    projected
        .iter()
        .zip(&direct)
        .try_for_each(|(a, b)| within().eq_within_tols(a, b))
}

#[test]
fn each_quadrature_function_sees_only_nearby_functions() {
    let mesh = square(40);
    let approximation = basis(&mesh, 0.15, 2.6, 3);
    let quadrature = basis(&mesh, 0.075, 2.6, 5);
    let gradients = mesh
        .projected_gradients(&approximation, &quadrature)
        .unwrap();
    let elements = |basis: &Basis, function: usize| -> FxHashSet<usize> {
        basis.values[function]
            .iter()
            .flat_map(|&(node, _)| mesh.node_element_connectivity()[node].iter().copied())
            .collect()
    };
    let mut disjoint = 0;
    gradients
        .values
        .iter()
        .enumerate()
        .for_each(|(point, entries)| {
            let support = elements(&quadrature, point);
            (0..approximation.seeds.len())
                .filter(|&function| elements(&approximation, function).is_disjoint(&support))
                .for_each(|function| {
                    disjoint += 1;
                    assert!(
                        entries.iter().all(|&(f, _)| f != function),
                        "a function with a disjoint support has a gradient"
                    );
                })
        });
    assert!(disjoint > 0, "every pair of supports overlapped");
}

#[test]
fn errors() {
    let mesh = square(4);
    let empty = Basis {
        seeds: vec![0],
        values: vec![vec![(0, 0.0)]],
    };
    let one = Basis {
        seeds: vec![0],
        values: vec![vec![(0, 1.0)]],
    };
    assert_eq!(
        mesh.projected_gradients(&one, &empty).unwrap_err(),
        "a quadrature function has no positive integral"
    );
    assert_eq!(
        quadrilateral().projected_gradients(&one, &one).unwrap_err(),
        "projected gradients require a triangular or tetrahedral mesh"
    );
}
