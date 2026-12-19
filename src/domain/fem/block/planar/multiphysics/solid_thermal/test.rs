use crate::{
    constitutive::{
        multiphysics::Canonical,
        solid::{
            PlaneStrain,
            thermoelastic::test::{
                BULK_MODULUS, COEFFICIENT_OF_THERMAL_EXPANSION,
                COEFFICIENT_OF_THERMAL_EXPANSION_SLOPE, REFERENCE_TEMPERATURE, SHEAR_MODULUS,
            },
            thermohyperelastic::NeoHookean,
        },
        thermal::conduction::{Fourier, test::THERMAL_CONDUCTIVITY},
    },
    domain::thermal::NodalTemperatures,
    fem::{
        NodalCoordinates, NodalVelocities,
        block::Block,
        element::planar::Triangle,
        multiphysics::solid_thermal::thermoelastic_thermal_conduction::{
            rates::ThermoelasticThermalConductionRateElements,
            steady::ThermoelasticThermalConductionElements,
        },
    },
    math::{
        EPSILON, Hessian, Quantity, Scalar, Tensor,
        assert::{Assert, AssertionError, perturbation},
    },
    units::{Length, Temperature, Velocity},
};

type Model = Canonical<PlaneStrain<NeoHookean>, Fourier>;

type PlanarBlock = Block<Model, Triangle, 1, 2, 3, 3>;

const NODES: usize = 4;
const CONNECTIVITY: [[usize; 3]; 2] = [[0, 1, 2], [1, 3, 2]];
const REFERENCE: [[Scalar; 2]; NODES] = [[0.0, 0.0], [2.0, 0.0], [0.0, 1.0], [2.0, 1.5]];

fn block() -> PlanarBlock {
    Block::from((
        Canonical::from((
            PlaneStrain(NeoHookean {
                bulk_modulus: BULK_MODULUS,
                shear_modulus: SHEAR_MODULUS,
                coefficient_of_thermal_expansion: COEFFICIENT_OF_THERMAL_EXPANSION,
                coefficient_of_thermal_expansion_slope: COEFFICIENT_OF_THERMAL_EXPANSION_SLOPE,
                reference_temperature: REFERENCE_TEMPERATURE,
            }),
            Fourier {
                thermal_conductivity: THERMAL_CONDUCTIVITY,
            },
        )),
        CONNECTIVITY.to_vec(),
        &REFERENCE.to_vec().into(),
        Quantity::<Length>::new(0.3),
    ))
}

fn coordinates() -> NodalCoordinates<2> {
    REFERENCE
        .map(|[a, b]| {
            [
                1.1 * a + 0.2 * b + 0.03 * (3.0 * b).sin(),
                -0.1 * a + 0.9 * b + 0.03 * (2.0 * a).cos(),
            ]
        })
        .to_vec()
        .into()
}

fn velocities() -> NodalVelocities<2> {
    (0..NODES)
        .map(|node| [0.1 + 0.03 * node as Scalar, -0.2 + 0.05 * node as Scalar])
        .collect::<Vec<_>>()
        .into()
}

fn temperatures() -> NodalTemperatures {
    (0..NODES)
        .map(|node| Temperature::kelvin(100.1 + 0.3 * node as Scalar))
        .collect()
}

#[test]
fn the_stiffnesses_of_the_assembly_are_the_derivatives_of_its_forces() -> Result<(), AssertionError>
{
    let block = block();
    let stiffnesses = ThermoelasticThermalConductionElements::<2>::nodal_stiffnesses(
        &block,
        &coordinates(),
        &temperatures(),
    )?;
    let forces = |coordinates: &NodalCoordinates<2>, temperatures: &NodalTemperatures| {
        ThermoelasticThermalConductionElements::<2>::nodal_forces(&block, coordinates, temperatures)
    };
    (0..NODES).try_for_each(|node_b| {
        (0..3).try_for_each(|dof| {
            let (forward, backward) = if dof < 2 {
                let mut stepped = coordinates();
                stepped[node_b][dof] += perturbation::<Length>(0.5 * EPSILON);
                let forward = forces(&stepped, &temperatures())?;
                stepped[node_b][dof] -= perturbation::<Length>(EPSILON);
                (forward, forces(&stepped, &temperatures())?)
            } else {
                let mut stepped = temperatures();
                stepped[node_b] += perturbation::<Temperature>(0.5 * EPSILON);
                let forward = forces(&coordinates(), &stepped)?;
                stepped[node_b] -= perturbation::<Temperature>(EPSILON);
                (forward, forces(&coordinates(), &stepped)?)
            };
            (0..NODES).try_for_each(|node_a| {
                (0..3).try_for_each(|row| {
                    let difference = if row < 2 {
                        (forward[node_a].0[row] - backward[node_a].0[row]).value()
                    } else {
                        (forward[node_a].1 - backward[node_a].1).value()
                    };
                    Assert::default().eq_within_fd_tol(
                        difference / EPSILON,
                        stiffnesses.entry(3 * node_a + row, 3 * node_b + dof),
                    )
                })
            })
        })
    })
}

#[test]
fn at_rest_the_forces_of_the_assembly_are_the_steady_forces() -> Result<(), AssertionError> {
    let block = block();
    let steady = ThermoelasticThermalConductionElements::<2>::nodal_forces(
        &block,
        &coordinates(),
        &temperatures(),
    )?;
    let at_rest = (0..NODES).map(|_| [0.0; 2]).collect::<Vec<_>>().into();
    let transient = ThermoelasticThermalConductionRateElements::<2>::nodal_forces(
        &block,
        &coordinates(),
        &at_rest,
        &temperatures(),
    )?;
    assert!(steady.iter().any(|force| force.1.value() != 0.0));
    steady
        .iter()
        .zip(transient.iter())
        .try_for_each(|(steady, transient)| {
            (0..2)
                .try_for_each(|i| Assert::default().eq_within_tols(steady.0[i], &transient.0[i]))?;
            Assert::default().eq_within_tols(steady.1, &transient.1)
        })
}

#[test]
fn the_heatings_of_the_assembly_are_the_derivatives_of_its_heat_forces()
-> Result<(), AssertionError> {
    let block = block();
    let (_, heatings) = ThermoelasticThermalConductionRateElements::<2>::nodal_stiffnesses(
        &block,
        &coordinates(),
        &velocities(),
        &temperatures(),
    )?;
    let forces = |velocities: &NodalVelocities<2>| {
        ThermoelasticThermalConductionRateElements::<2>::nodal_forces(
            &block,
            &coordinates(),
            velocities,
            &temperatures(),
        )
    };
    let shares = |a: usize, b: usize| {
        CONNECTIVITY
            .iter()
            .any(|nodes| nodes.contains(&a) && nodes.contains(&b))
    };
    let mut checked = 0;
    (0..NODES).try_for_each(|node_b| {
        (0..2).try_for_each(|k| {
            let mut stepped = velocities();
            stepped[node_b][k] += perturbation::<Velocity>(0.5 * EPSILON);
            let forward = forces(&stepped)?;
            stepped[node_b][k] -= perturbation::<Velocity>(EPSILON);
            let backward = forces(&stepped)?;
            (0..NODES)
                .filter(|&node_a| shares(node_a, node_b))
                .try_for_each(|node_a| {
                    checked += 1;
                    assert!(heatings[node_a][node_b][k].value() != 0.0);
                    Assert::default().eq_within_fd_tol(
                        (forward[node_a].1 - backward[node_a].1)
                            / perturbation::<Velocity>(EPSILON),
                        &heatings[node_a][node_b][k],
                    )
                })
        })
    })?;
    assert!(checked > 0);
    Ok(())
}
