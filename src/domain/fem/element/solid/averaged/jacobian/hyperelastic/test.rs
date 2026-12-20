use super::super::{
    AveragedJacobianElement, VolumeAverage,
    test::{HEXAHEDRON, pushed, stretched, within},
};
use crate::{
    constitutive::solid::hyperelastic::{Hyperelastic, NeoHookean},
    domain::item::solid::{SolidItem, hyperelastic::HyperelasticItem},
    fem::element::{ElementNodalReferenceCoordinates, FiniteElement, linear::Hexahedron},
    math::{Quantity, Tensor, assert::AssertionError},
    mechanics::DeformationGradient,
    units::{Energy, Stress, Volume},
};

type Wrapped<E> = AveragedJacobianElement<E, VolumeAverage>;

fn neo_hookean() -> NeoHookean {
    NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    }
}

fn mean_dilatation_energy<C: Hyperelastic>(
    model: &C,
    reference: &Hexahedron,
    current: [[f64; 3]; 8],
) -> crate::math::Quantity<Energy> {
    let deformation_gradients = reference.deformation_gradients(&current.into());
    let jacobians = deformation_gradients
        .iter()
        .map(|deformation_gradient| deformation_gradient.determinant())
        .collect::<Vec<_>>();
    let weights = reference.integration_weights();
    let volume = weights.iter().copied().sum::<Quantity<Volume>>();
    let mean = deformation_gradients
        .iter()
        .zip(&jacobians)
        .zip(weights)
        .map(|((_, jacobian), weight)| jacobian * (weight / volume).value())
        .sum::<f64>();
    let isochoric = deformation_gradients
        .iter()
        .zip(&jacobians)
        .zip(weights)
        .map(|((deformation_gradient, jacobian), weight)| {
            model
                .helmholtz_free_energy_density(&(deformation_gradient * jacobian.cbrt().recip()))
                .unwrap()
                * weight
        })
        .sum::<crate::math::Quantity<Energy>>();
    let scale = mean.cbrt();
    let dilatation =
        DeformationGradient::from([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, scale]]);
    isochoric + model.helmholtz_free_energy_density(&dilatation).unwrap() * volume
}

#[test]
fn the_energy_of_a_hexahedron_is_the_energy_of_mean_dilatation() -> Result<(), AssertionError> {
    let reference = Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON));
    let wrapped = Wrapped::from((reference.clone(), VolumeAverage));
    let current = pushed(HEXAHEDRON);
    let energy = wrapped
        .helmholtz_free_energy(&neo_hookean(), &current.into())
        .unwrap();
    let unaveraged = reference
        .helmholtz_free_energy(&neo_hookean(), &current.into())
        .unwrap();
    assert!((energy - unaveraged).value().abs() > 1e-4);
    within(1e-10).eq_within_tols(
        energy.value(),
        &mean_dilatation_energy(&neo_hookean(), &reference, current).value(),
    )
}

#[test]
fn the_energy_of_an_element_that_is_deformed_alike_at_its_points_is_not_changed()
-> Result<(), AssertionError> {
    let reference = Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON));
    let current = stretched(HEXAHEDRON);
    within(1e-12).eq_within_tols(
        Wrapped::from((reference.clone(), VolumeAverage))
            .helmholtz_free_energy(&neo_hookean(), &current.into())
            .unwrap()
            .value(),
        &reference
            .helmholtz_free_energy(&neo_hookean(), &current.into())
            .unwrap()
            .value(),
    )
}
