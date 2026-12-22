use super::fixed_and_moving;
use crate::{
    domain::Stepping,
    math::{
        Matrix, Vector,
        integrate::IntegrationError,
        optimize::{EqualityConstraint, Prescription},
    },
};

fn refused(constraint: EqualityConstraint, stepping: Stepping) -> String {
    match fixed_and_moving(vec![constraint], 4, stepping, "this scheme") {
        Err(IntegrationError::Intermediate(message)) => message,
        result => panic!("{result:?}"),
    }
}

#[test]
fn what_is_both_fixed_and_moved_is_fixed() {
    let (fixed, moving) = fixed_and_moving(
        vec![
            EqualityConstraint::None,
            EqualityConstraint::Fixed(vec![2]),
            EqualityConstraint::Prescribed(vec![
                (3, Prescription::Offset(1.0)),
                (2, Prescription::Absolute(1.0)),
                (1, Prescription::Absolute(1.0)),
                (0, Prescription::Initial),
            ]),
        ],
        4,
        Stepping::Explicit,
        "this scheme",
    )
    .unwrap();
    assert!(fixed.into_iter().eq([0, 2]));
    assert!(moving.into_iter().eq([1, 3]));
}

#[test]
fn multipliers_are_taken_by_implicit_steps_only() {
    let multipliers = || EqualityConstraint::Multipliers(vec![(1, Prescription::Offset(1.0))]);
    let message = refused(multipliers(), Stepping::Explicit);
    assert!(
        message.contains("multipliers") && message.contains("this scheme"),
        "{message}"
    );
    let (_, moving) =
        fixed_and_moving(vec![multipliers()], 4, Stepping::Implicit, "this scheme").unwrap();
    assert!(moving.into_iter().eq([1]));
}

#[test]
fn linear_constraints_are_refused() {
    let constraint = EqualityConstraint::Linear(Matrix::zero(1, 4), Vector::zero(1));
    let message = refused(constraint, Stepping::Implicit);
    assert!(message.contains("Linear"), "{message}");
}

#[test]
fn a_degree_of_freedom_that_is_not_in_the_model_is_refused() {
    for constraint in [
        EqualityConstraint::Fixed(vec![4]),
        EqualityConstraint::Prescribed(vec![(4, Prescription::Offset(1.0))]),
    ] {
        let message = refused(constraint, Stepping::Explicit);
        assert!(
            message.contains("4") && message.contains("not in the model"),
            "{message}"
        );
    }
}
