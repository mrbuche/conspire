use super::*;
use crate::{
    constitutive::ConstitutiveError,
    math::assert::{Assert, AssertionError},
    units::{Energy, Stress},
};

fn weights() -> Vec<Quantity<Volume>> {
    [0.5, 1.5, 2.0].map(Quantity::<Volume>::new).to_vec()
}

#[test]
fn the_integral_is_the_sum_of_the_densities_times_the_weights() -> Result<(), AssertionError> {
    let densities = [4.0, -2.0, 3.0].map(|density| Ok(Quantity::<Stress>::new(density)));
    let energy: Quantity<Energy> =
        integrate(densities, &weights()).map_err(|error| AssertionError {
            message: error.source.to_string(),
        })?;
    Assert::default().eq_within_tols(energy.value(), &(4.0 * 0.5 - 2.0 * 1.5 + 3.0 * 2.0))
}

#[test]
fn a_failure_is_reported_with_the_point_where_it_happened() {
    let densities = [
        Ok(Quantity::<Stress>::new(1.0)),
        Err(ConstitutiveError::MaximumExtensibility),
        Ok(Quantity::<Stress>::new(1.0)),
    ];
    let error = integrate::<_, Quantity<Energy>>(densities, &weights())
        .err()
        .unwrap();
    assert_eq!(error.point, 1)
}
