use super::right_derivatives;
use crate::{
    constitutive::solid::hyperelastic_plastic::incremental::{
        Coefficients, SIZE, basis, increment,
    },
    math::{ContractThirdFourthWithFirstSecond, Quantity, Rank2, Tensor},
    mechanics::{FlowDirectionPlastic, MandelStressElastic, Scalar},
};

fn stress() -> MandelStressElastic {
    MandelStressElastic::from([[1.3, 0.7, -0.4], [0.7, -0.9, 1.1], [-0.4, 1.1, -0.4]])
}

fn cases() -> [Coefficients; 6] {
    [
        [0.05, -0.03, 0.04, 0.02, -0.06],
        [0.4, 0.3, -0.5, 0.2, 0.1],
        [0.0, 0.3, 0.0, 0.0, 0.0],
        [0.0, 0.3, 1e-10, 0.0, 0.0],
        [0.0, 0.3, 1e-6, 0.0, 1e-6],
        [1e-9, 1e-9, 0.0, 0.0, 0.0],
    ]
    .map(Coefficients::from)
}

fn repeated(a: Scalar, b: Scalar) -> Scalar {
    (b.exp() - a.exp() - (b - a) * a.exp()) / ((b - a) * (b - a))
}

#[test]
fn the_second_divided_difference_of_the_exponential_has_the_known_values() {
    let tol = 1e-12;
    let e = core::f64::consts::E;
    for (nodes, exact) in [
        ([0.0, 0.0, 0.0], 0.5),
        ([1.0, 1.0, 1.0], e / 2.0),
        ([0.0, 1.0, 1.0], 1.0),
        ([1.0, 0.0, 1.0], 1.0),
        ([0.0, 0.0, 1.0], e - 2.0),
        ([0.0, 1.0, 2.0], (e * e - 2.0 * e + 1.0) / 2.0),
        ([0.0, 0.0, 0.0999], repeated(0.0, 0.0999)),
        ([0.0999, 0.0, 0.0], repeated(0.0, 0.0999)),
        ([0.0, 0.0, 0.1001], repeated(0.0, 0.1001)),
        ([0.3, 0.3, 0.3 + 1e-9], 0.5 * (0.3_f64 + 1e-9 / 3.0).exp()),
    ] {
        let [a, b, c] = nodes;
        let value = super::divided_difference(a, b, c);
        assert!(
            (value - exact).abs() <= tol * exact.abs().max(1.0),
            "exp[{a},{b},{c}]: {value} vs {exact}",
        );
    }
}

fn contraction(z: &FlowDirectionPlastic) -> Scalar {
    (stress().transpose() * z).trace().value()
}

#[test]
fn the_right_derivative_is_the_exponential_derivative_times_the_inverse() {
    for c in cases() {
        let e = increment(&c);
        let (z, _) = right_derivatives(&e, &stress()).unwrap();
        let derivative = e.dexpm().unwrap();
        let inverse = (&e * -1.0).expm().unwrap();
        for (k, (z, direction)) in z.iter().zip(basis().iter()).enumerate() {
            let exact = (&derivative).contract_third_fourth_with_first_second(direction) * &inverse;
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (z[i][j].value() - exact[i][j].value()).abs() <= 1e-7,
                        "case {c:?} Z[{k}][{i}][{j}]: {} vs {}",
                        z[i][j].value(),
                        exact[i][j].value(),
                    );
                }
            }
        }
    }
}

#[test]
fn the_stress_contraction_is_the_derivative_of_the_right_derivative() {
    let step = 1e-6;
    for c in cases() {
        let (_, t) = right_derivatives(&increment(&c), &stress()).unwrap();
        for k in 0..SIZE {
            for l in 0..SIZE {
                let shifted = |sign: Scalar| {
                    let mut shifted = c.clone();
                    shifted[l] += Quantity::new(sign * step);
                    let (z, _) = right_derivatives(&increment(&shifted), &stress()).unwrap();
                    contraction(&z[k])
                };
                let fd = (shifted(1.0) - shifted(-1.0)) / (2.0 * step);
                assert!(
                    (fd - t[k][l].value()).abs() <= 1e-6 * t[k][l].value().abs().max(1.0),
                    "case {c:?} T[{k}][{l}]: fd {fd} vs {}",
                    t[k][l].value(),
                );
            }
        }
    }
}
