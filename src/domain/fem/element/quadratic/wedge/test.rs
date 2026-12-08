use crate::{
    fem::element::{
        ElementNodalCoordinates, ElementNodalReferenceCoordinates, ElementNodalVelocities,
        FiniteElement, GradientVectors,
        quadratic::wedge::{G, M, N, Wedge},
        test::test_finite_element,
    },
    math::{
        Scalar, ScalarList, Tensor,
        assert::{Assert, AssertionError},
    },
    mechanics::DeformationGradient,
};

fn reference_coordinates() -> ElementNodalReferenceCoordinates<N> {
    ElementNodalReferenceCoordinates::from([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [1.0, 0.0, 0.5],
        [0.0, 1.0, 0.5],
        [0.5, 0.0, 1.0],
        [0.5, 0.5, 1.0],
        [0.0, 0.5, 1.0],
    ])
}

test_finite_element!(Wedge);

#[test]
fn the_rule_integrates_the_monomials_of_its_degrees_exactly() -> Result<(), AssertionError> {
    let factorial = |n: i32| (1..=n).map(|m| m as Scalar).product::<Scalar>();
    let points = Wedge::integration_points();
    let weights = Wedge::parametric_weights();
    (0..=3).try_for_each(|i| {
        (0..=3 - i).try_for_each(|j| {
            (0..=5).try_for_each(|k| {
                let triangle = factorial(i) * factorial(j) / factorial(i + j + 2);
                let height = if k % 2 == 0 {
                    2.0 / (k + 1) as Scalar
                } else {
                    0.0
                };
                Assert {
                    abs_tol: 1e-14,
                    rel_tol: 1e-14,
                    ..Assert::default()
                }
                .eq_within_tols(
                    points
                        .iter()
                        .zip(weights.iter())
                        .map(|(point, weight)| {
                            let [xi_1, xi_2, xi_3]: [Scalar; 3] = point.clone().into();
                            weight * xi_1.powi(i) * xi_2.powi(j) * xi_3.powi(k)
                        })
                        .sum::<Scalar>(),
                    &(triangle * height),
                )
            })
        })
    })
}
