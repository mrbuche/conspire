use crate::{
    constitutive::{electrical::dielectric::Linear, thermal::conduction::Fourier},
    domain::{
        Model, diffusion::DiffusionElements, electrical::NodalPotentials, nodal::block::Block,
        thermal::NodalTemperatures,
    },
    math::{
        Hessian, Tensor,
        assert::{Assert, AssertionError},
    },
    units::{ElectricPotential, Temperature},
};

type Dielectric = Model<Block<Linear>, 3>;
type Conductor = Model<Block<Fourier>, 3>;

fn near(a: f64, b: f64, tolerance: f64) -> Result<(), AssertionError> {
    Assert {
        abs_tol: tolerance * b.abs().max(1.0),
        rel_tol: 0.0,
        ..Default::default()
    }
    .eq_within_tols(a, &b)
}

pub(crate) fn the_charge_is_the_potential_gradient(
    model: &Dielectric,
    initial: &NodalPotentials,
) -> Result<(), AssertionError> {
    let charges = model.nodal_forces(initial)?;
    let step = 1e-4;
    (0..initial.len()).try_for_each(|node| {
        let shifted = |sign: f64| {
            let mut shifted = initial.clone();
            shifted[node] += ElectricPotential::volts(sign * step);
            model.potential(&shifted).unwrap().value()
        };
        near(
            (shifted(1.0) - shifted(-1.0)) / (2.0 * step),
            charges[node].value(),
            1e-6,
        )
    })
}

pub(crate) fn the_stiffness_is_the_symmetric_derivative_of_the_charge(
    model: &Dielectric,
    initial: &NodalPotentials,
) -> Result<(), AssertionError> {
    let stiffnesses = model.nodal_stiffnesses(initial)?;
    let step = 1.0;
    (0..initial.len()).try_for_each(|column| {
        let shifted = |sign: f64| {
            let mut shifted = initial.clone();
            shifted[column] += ElectricPotential::volts(sign * step);
            model.nodal_forces(&shifted).unwrap()
        };
        let (up, down) = (shifted(1.0), shifted(-1.0));
        (0..initial.len()).try_for_each(|row| {
            near(
                (up[row].value() - down[row].value()) / (2.0 * step),
                stiffnesses.entry(row, column),
                1e-8,
            )?;
            near(
                stiffnesses.entry(row, column),
                stiffnesses.entry(column, row),
                1e-12,
            )
        })
    })
}

pub(crate) fn charge_is_conserved_and_a_uniform_potential_has_none(
    model: &Dielectric,
    initial: &NodalPotentials,
) -> Result<(), AssertionError> {
    near(
        model
            .nodal_forces(initial)?
            .iter()
            .map(|charge| charge.value())
            .sum::<f64>(),
        0.0,
        1e-12,
    )?;
    let uniform: NodalPotentials = vec![ElectricPotential::volts(7.3); initial.len()]
        .into_iter()
        .collect();
    model
        .nodal_forces(&uniform)?
        .iter()
        .try_for_each(|charge| near(charge.value(), 0.0, 1e-12))
}

pub(crate) fn the_charges_match_the_heat_flows_of_a_conductor_with_the_same_number(
    model: &Dielectric,
    conductor: &Conductor,
    initial: &NodalPotentials,
) -> Result<(), AssertionError> {
    let charges = model.nodal_forces(initial)?;
    let flows = conductor.nodal_forces(
        &initial
            .iter()
            .map(|volts| Temperature::kelvin(volts.value()))
            .collect::<NodalTemperatures>(),
    )?;
    (0..initial.len()).try_for_each(|node| near(charges[node].value(), flows[node].value(), 1e-12))
}

macro_rules! electrical_tests {
    ($model:path, $conductor:path, $initial:path) => {
        use $crate::domain::nodal::block::electrical::test as shared;
        use $crate::math::assert::AssertionError;
        #[test]
        fn the_charge_is_the_potential_gradient() -> Result<(), AssertionError> {
            shared::the_charge_is_the_potential_gradient(&$model(), &$initial())
        }
        #[test]
        fn the_stiffness_is_the_symmetric_derivative_of_the_charge() -> Result<(), AssertionError> {
            shared::the_stiffness_is_the_symmetric_derivative_of_the_charge(&$model(), &$initial())
        }
        #[test]
        fn charge_is_conserved_and_a_uniform_potential_has_none() -> Result<(), AssertionError> {
            shared::charge_is_conserved_and_a_uniform_potential_has_none(&$model(), &$initial())
        }
        #[test]
        fn the_charges_match_the_heat_flows_of_a_conductor_with_the_same_number()
        -> Result<(), AssertionError> {
            shared::the_charges_match_the_heat_flows_of_a_conductor_with_the_same_number(
                &$model(),
                &$conductor(),
                &$initial(),
            )
        }
    };
}

#[cfg(feature = "cbm")]
mod cbm {
    use super::{Conductor, Dielectric};
    use crate::{
        cbm::NodalReferenceCoordinates,
        constitutive::{electrical::dielectric::Linear, thermal::conduction::Fourier},
        domain::{electrical::NodalPotentials, nodal::block::Block},
        geometry::mesh::PrimitiveConnectivity,
        units::{ElectricPotential, Permittivity, PowerPerLengthTemperature},
    };

    const COORDINATES: [[f64; 3]; 5] = [
        [0.1, 0.2, 0.0],
        [1.3, 0.1, 0.2],
        [0.2, 0.9, 0.1],
        [0.3, 0.4, 1.2],
        [1.5, 1.4, 1.3],
    ];

    fn reference() -> NodalReferenceCoordinates<3> {
        COORDINATES.into()
    }

    fn connectivity() -> PrimitiveConnectivity<3, 4> {
        vec![[0, 1, 2, 3], [1, 2, 3, 4]].into()
    }

    fn model() -> Dielectric {
        (
            Block::<Linear>::from((
                Linear {
                    permittivity: Permittivity::farads_per_meter(2.5),
                },
                connectivity(),
                &reference(),
            )),
            reference(),
        )
            .into()
    }

    fn conductor() -> Conductor {
        (
            Block::<Fourier>::from((
                Fourier {
                    thermal_conductivity: PowerPerLengthTemperature::watts_per_meter_kelvin(2.5),
                },
                connectivity(),
                &reference(),
            )),
            reference(),
        )
            .into()
    }

    fn initial() -> NodalPotentials {
        [3.0, 11.0, -4.0, 7.5, 0.5]
            .map(ElectricPotential::volts)
            .into()
    }

    electrical_tests!(model, conductor, initial);
}

#[cfg(feature = "sph")]
mod sph {
    use super::{Conductor, Dielectric};
    use crate::{
        constitutive::{electrical::dielectric::Linear, thermal::conduction::Fourier},
        domain::{
            electrical::NodalPotentials,
            nodal::block::Block,
            sph::test::{reference, support, volumes},
        },
        units::{ElectricPotential, Permittivity, PowerPerLengthTemperature},
    };

    const SIDE: usize = 4;

    fn model() -> Dielectric {
        (
            Block::try_from((
                Linear {
                    permittivity: Permittivity::farads_per_meter(2.5),
                },
                &reference(SIDE),
                volumes(SIDE),
                support(),
            ))
            .unwrap(),
            reference(SIDE),
        )
            .into()
    }

    fn conductor() -> Conductor {
        (
            Block::try_from((
                Fourier {
                    thermal_conductivity: PowerPerLengthTemperature::watts_per_meter_kelvin(2.5),
                },
                &reference(SIDE),
                volumes(SIDE),
                support(),
            ))
            .unwrap(),
            reference(SIDE),
        )
            .into()
    }

    fn initial() -> NodalPotentials {
        (0..SIDE * SIDE * SIDE)
            .map(|particle| ElectricPotential::volts(1.5 * ((7 * particle) % 11) as f64 - 7.5))
            .collect()
    }

    electrical_tests!(model, conductor, initial);
}
