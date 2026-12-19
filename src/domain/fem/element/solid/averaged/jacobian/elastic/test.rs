use super::super::{
    AveragedJacobianElement, VolumeAverage,
    test::{HEXAHEDRON, QUADRILATERAL, pushed, stretched, within},
};
use crate::{
    constitutive::{
        ConstitutiveError, Unavailable,
        solid::{
            PlaneStrain,
            hyperelastic::{Hyperelastic, NeoHookean},
        },
    },
    domain::item::solid::{SolidItem, elastic::ElasticItem, hyperelastic::HyperelasticItem},
    fem::element::{
        ElementNodalReferenceCoordinates, FiniteElement, IntegrationData,
        linear::{Hexahedron, Tetrahedron},
        planar::Quadrilateral,
    },
    math::{Current, Tensor, TensorRank1List, assert::AssertionError},
    mechanics::{DeformationGradientList, DeformationGradientRateList, Force},
    units::{Length, Stress, Velocity},
};

fn neo_hookean() -> NeoHookean {
    NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    }
}

type Wrapped<E> = AveragedJacobianElement<E, VolumeAverage>;

fn are_the_derivative_of_the_energy<E, C, const G: usize, const M: usize, const N: usize>(
    element: E,
    model: &C,
    current: [[f64; M]; N],
) -> Result<(), AssertionError>
where
    E: FiniteElement<G, M, N, N>
        + IntegrationData<G, N, M>
        + SolidItem<
            Coordinates = TensorRank1List<M, Current, N, Length>,
            Velocities = TensorRank1List<M, Current, N, Velocity>,
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        >,
    C: Hyperelastic,
{
    let wrapped = Wrapped::from((element, VolumeAverage));
    let forces = wrapped.nodal_forces(model, &current.into()).unwrap();
    let step = 1e-6;
    (0..N).try_for_each(|node| {
        (0..M).try_for_each(|direction| {
            let energy = |change: f64| {
                let mut coordinates = current;
                coordinates[node][direction] += change;
                wrapped
                    .helmholtz_free_energy(model, &coordinates.into())
                    .unwrap()
                    .value()
            };
            within(1e-7).eq_within_tols(
                forces[node][direction].value(),
                &((energy(step) - energy(-step)) / (2.0 * step)),
            )
        })
    })
}

#[test]
fn the_forces_of_a_hexahedron_are_the_derivative_of_its_energy() -> Result<(), AssertionError> {
    are_the_derivative_of_the_energy::<_, _, 8, 3, 8>(
        Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON)),
        &neo_hookean(),
        pushed(HEXAHEDRON),
    )
}

#[test]
fn the_forces_of_a_quadrilateral_are_the_derivative_of_its_energy() -> Result<(), AssertionError> {
    are_the_derivative_of_the_energy::<_, _, 4, 2, 4>(
        Quadrilateral::from((QUADRILATERAL.into(), Length::meters(0.3))),
        &PlaneStrain(neo_hookean()),
        pushed(QUADRILATERAL),
    )
}

#[test]
fn the_forces_of_an_element_with_one_point_are_not_changed() -> Result<(), AssertionError> {
    let nodes = [[0.0; 3], [1.0, 0.1, 0.0], [0.2, 1.0, 0.1], [0.1, 0.2, 1.3]];
    let reference = Tetrahedron::<1>::from(ElementNodalReferenceCoordinates::from(nodes));
    let current = pushed(nodes);
    within(1e-12).eq_within_tols(
        Wrapped::from((reference.clone(), VolumeAverage))
            .nodal_forces(&neo_hookean(), &current.into())
            .unwrap(),
        &reference
            .nodal_forces(&neo_hookean(), &current.into())
            .unwrap(),
    )
}

#[test]
fn the_forces_of_an_element_that_is_deformed_alike_at_its_points_are_not_changed()
-> Result<(), AssertionError> {
    let reference = Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON));
    let current = stretched(HEXAHEDRON);
    within(1e-12).eq_within_tols(
        Wrapped::from((reference.clone(), VolumeAverage))
            .nodal_forces(&neo_hookean(), &current.into())
            .unwrap(),
        &reference
            .nodal_forces(&neo_hookean(), &current.into())
            .unwrap(),
    )
}

#[test]
fn the_forces_of_a_quadrilateral_that_is_deformed_alike_at_its_points_are_not_changed()
-> Result<(), AssertionError> {
    let reference = Quadrilateral::from((QUADRILATERAL.into(), Length::meters(0.3)));
    let current = stretched(QUADRILATERAL);
    let model = PlaneStrain(neo_hookean());
    within(1e-12).eq_within_tols(
        Wrapped::from((reference.clone(), VolumeAverage))
            .nodal_forces(&model, &current.into())
            .unwrap(),
        &reference.nodal_forces(&model, &current.into()).unwrap(),
    )
}

#[test]
fn the_forces_on_the_nodes_add_up_to_nothing() -> Result<(), AssertionError> {
    let wrapped = Wrapped::from((
        Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON)),
        VolumeAverage,
    ));
    let forces = wrapped
        .nodal_forces(&neo_hookean(), &pushed(HEXAHEDRON).into())
        .unwrap();
    assert!(forces.iter().any(|force| force.norm().value() > 1e-3));
    within(1e-12).eq_within_tols(forces.iter().cloned().sum::<Force>(), &[0.0; 3].into())
}

#[test]
fn the_stiffnesses_are_not_available_yet() {
    let wrapped = Wrapped::from((
        Hexahedron::from(ElementNodalReferenceCoordinates::from(HEXAHEDRON)),
        VolumeAverage,
    ));
    assert!(matches!(
        wrapped
            .nodal_stiffnesses(&neo_hookean(), &pushed(HEXAHEDRON).into())
            .map_err(|error| error.source),
        Err(ConstitutiveError::Unavailable(
            Unavailable::StiffnessesOfAveragedJacobian
        ))
    ));
}
