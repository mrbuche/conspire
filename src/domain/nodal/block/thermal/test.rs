use crate::{
    constitutive::thermal::conduction::Fourier,
    domain::{
        ElementModel, Model, NodalReferenceCoordinates,
        block::{Elements, Items, finalize_node_neighbors, lumped::LumpedItems},
        diffusion::DiffusionElements,
        lumping::Lumped,
        nodal::{block::Block, node::thermal::ThermalNode},
        thermal::{
            NodalTemperatures,
            time_scale::ThermalTimeScaleElements,
            transient::{
                NodalTemperatureRatesHistory, NodalTemperaturesHistory, Stability,
                ThermalConductionImplicitTransient, ThermalConductionTransient,
                test::fixed_temperatures,
            },
        },
        time_scale::largest_eigenvalue,
    },
    math::{
        Hessian, Quantity, Tensor,
        assert::{Assert, AssertionError},
        integrate::{BackwardEuler, Euler},
        optimize::{NewtonRaphson, Tolerances},
    },
    units::{PowerPerTemperature, Temperature, Time, VolumetricHeatCapacity},
};

type B = Block<Fourier, Quantity<VolumetricHeatCapacity>>;

fn near(a: f64, b: f64, tolerance: f64) -> Result<(), AssertionError> {
    Assert {
        abs_tol: tolerance * b.abs().max(1.0),
        rel_tol: 0.0,
        ..Default::default()
    }
    .eq_within_tols(a, &b)
}

fn times(dt: f64, steps: usize) -> Vec<Quantity<Time>> {
    (0..=steps)
        .map(|step| Time::seconds(step as f64 * dt))
        .collect()
}

fn uniform(temperature: f64, number: usize) -> NodalTemperatures {
    vec![Temperature::kelvin(temperature); number]
        .into_iter()
        .collect()
}

fn heat(capacities: &[f64], temperatures: &NodalTemperatures) -> f64 {
    capacities
        .iter()
        .zip(temperatures.iter())
        .map(|(capacity, temperature)| capacity * temperature.value())
        .sum()
}

fn capacities_of(model: &Model<B, 3>) -> Vec<f64> {
    model
        .nodal_lumped_heat_capacities()
        .iter()
        .map(|capacity| capacity.value())
        .collect()
}

pub(crate) fn global_time_scale(model: &Model<B, 3>, temperatures: &NodalTemperatures) -> f64 {
    let stiffnesses = model.nodal_stiffnesses(temperatures).unwrap();
    let capacities = model.nodal_lumped_heat_capacities();
    1.0 / largest_eigenvalue(
        temperatures.len(),
        |row, column| Quantity::<PowerPerTemperature>::new(stiffnesses.entry(row, column)),
        capacities.as_slice(),
    )
    .value()
}

pub(crate) fn time_scale_bound(model: &Model<B, 3>, temperatures: &NodalTemperatures) -> f64 {
    model
        .fastest_diffusive_time_scale(model.coordinates(), temperatures)
        .unwrap()
        .value()
}

pub(crate) fn a_linear_temperature_field_has_its_gradient_at_every_particle(
    block: &Block<Fourier>,
    reference: &NodalReferenceCoordinates<3>,
) -> Result<(), AssertionError> {
    let gradient = [3.0, -2.0, 5.0];
    let field: NodalTemperatures = reference
        .iter()
        .map(|x| {
            Temperature::kelvin(
                300.0
                    + gradient[0] * x[0].value()
                    + gradient[1] * x[1].value()
                    + gradient[2] * x[2].value(),
            )
        })
        .collect();
    block.nodes.iter().try_for_each(|node| {
        let found = node.temperature_gradient(&field);
        (0..3).try_for_each(|i| near(found[i].value(), gradient[i], 1e-10))
    })
}

pub(crate) fn the_nodal_heating_is_the_potential_gradient(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
) -> Result<(), AssertionError> {
    let forces = model.nodal_forces(initial)?;
    let step = 1e-4;
    (0..initial.len()).try_for_each(|node| {
        let shifted = |sign: f64| {
            let mut shifted = initial.clone();
            shifted[node] += Temperature::kelvin(sign * step);
            model.potential(&shifted).unwrap().value()
        };
        near(
            (shifted(1.0) - shifted(-1.0)) / (2.0 * step),
            forces[node].value(),
            1e-6,
        )
    })
}

pub(crate) fn the_stiffness_is_the_symmetric_derivative_of_the_heating(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
) -> Result<(), AssertionError> {
    let stiffnesses = model.nodal_stiffnesses(initial)?;
    let step = 1.0;
    (0..initial.len()).try_for_each(|column| {
        let shifted = |sign: f64| {
            let mut shifted = initial.clone();
            shifted[column] += Temperature::kelvin(sign * step);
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

pub(crate) fn heat_is_conserved_and_a_uniform_temperature_does_not_flow(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
) -> Result<(), AssertionError> {
    near(
        model
            .nodal_forces(initial)?
            .iter()
            .map(|flow| flow.value())
            .sum::<f64>(),
        0.0,
        1e-9,
    )?;
    model
        .nodal_forces(&uniform(300.0, initial.len()))?
        .iter()
        .try_for_each(|flow| near(flow.value(), 0.0, 1e-9))
}

pub(crate) fn the_solver_pattern_covers_every_stored_stiffness(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
) {
    let mut neighbors = vec![Vec::new(); initial.len()];
    model.node_neighbors(&mut neighbors);
    finalize_node_neighbors(&mut neighbors);
    let stiffnesses = model.nodal_stiffnesses(initial).unwrap();
    stiffnesses.iter().enumerate().for_each(|(a, row)| {
        row.entries()
            .for_each(|(b, _)| assert!(neighbors[a].contains(&b), "({a}, {b}) is not covered"))
    });
}

pub(crate) fn a_node_is_diffusive_across_its_neighbors_with_the_share_each_has_of_its_own_capacity(
    block: impl Fn() -> Block<Fourier>,
    reference: &NodalReferenceCoordinates<3>,
) {
    let capacities: Vec<Quantity<VolumetricHeatCapacity>> = (0..reference.len())
        .map(|node| Quantity::new(1.0e6 * (1.0 + node as f64)))
        .collect();
    let block = block().with_heat_capacity(capacities.clone());
    (0..reference.len()).for_each(|item| {
        let shares = LumpedItems::lumps_of(&block, item, reference);
        let expected: Vec<_> = block
            .nodes_of(item)
            .iter()
            .map(|&neighbor| {
                capacities[neighbor] * block.nodes[neighbor].volume()
                    / block.nodes[neighbor].neighbors().len() as f64
            })
            .collect();
        assert_eq!(shares.len(), expected.len());
        shares
            .iter()
            .zip(&expected)
            .for_each(|(share, expected)| assert_eq!(share, expected))
    })
}

pub(crate) fn the_nodal_capacities_total_the_volumetric_capacity_times_the_volume(
    block: impl Fn() -> Block<Fourier>,
    reference: &NodalReferenceCoordinates<3>,
    capacity: Quantity<VolumetricHeatCapacity>,
) -> Result<(), AssertionError> {
    let block = block().with_heat_capacity(capacity);
    let volume: f64 = block.nodes.iter().map(|node| node.volume().value()).sum();
    let model: Model<B, 3> = (block, reference.clone()).into();
    let total: f64 = capacities_of(&model).iter().sum();
    near(total, capacity.value() * volume, 1e-10)
}

pub(crate) fn the_capacity_of_a_node_is_its_own_capacity_times_its_share_of_the_volume(
    block: impl Fn() -> Block<Fourier>,
    reference: &NodalReferenceCoordinates<3>,
) -> Result<(), AssertionError> {
    let unit: Quantity<VolumetricHeatCapacity> = Quantity::new(1.0);
    let shares = Model::from((block().with_heat_capacity(unit), reference.clone()))
        .nodal_lumped_heat_capacities();
    let capacities: Vec<Quantity<VolumetricHeatCapacity>> = (0..reference.len())
        .map(|node| Quantity::new(10.0 * (1.0 + node as f64)))
        .collect();
    let model: Model<Block<Fourier, Vec<Quantity<VolumetricHeatCapacity>>>, 3> =
        (block().with_heat_capacity(capacities), reference.clone()).into();
    let found = model.nodal_lumped_heat_capacities();
    (0..reference.len()).try_for_each(|node| {
        near(
            found[node].value(),
            10.0 * (1.0 + node as f64) * shares[node].value(),
            1e-10,
        )
    })
}

pub(crate) fn the_bound_does_not_pass_the_time_scale_of_the_system(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
) {
    let (patches, global) = (
        time_scale_bound(model, initial),
        global_time_scale(model, initial),
    );
    assert!(patches.is_finite() && patches > 0.0);
    assert!(patches <= global * (1.0 + 1e-6), "{patches} > {global}");
}

pub(crate) fn the_bound_is_the_largest_row_sum_over_the_heat_capacity(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
) -> Result<(), AssertionError> {
    let stiffnesses = model.nodal_stiffnesses(initial).unwrap();
    let capacities = capacities_of(model);
    let rate = (0..initial.len())
        .map(|row| {
            (0..initial.len())
                .map(|column| stiffnesses.entry(row, column).abs())
                .sum::<f64>()
                / capacities[row]
        })
        .fold(0.0, f64::max);
    Assert {
        abs_tol: 0.0,
        rel_tol: 1e-12,
        ..Default::default()
    }
    .eq_within_tols(time_scale_bound(model, initial), &(1.0 / rate))
}

pub(crate) fn an_insulated_body_conserves_its_heat_and_relaxes_to_the_mean(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
    dt: f64,
    steps: usize,
    stability: impl Stability<Model<B, 3>, Lumped>,
) -> Result<(), AssertionError> {
    let capacities = capacities_of(model);
    let (_, history, _) = ThermalConductionTransient::integrate(
        model,
        stability,
        Lumped,
        &Euler::default(),
        &times(dt, steps),
        initial.clone(),
        &(),
        &fixed_temperatures(&[]),
    )?;
    let last = history.iter().last().unwrap();
    near(heat(&capacities, last), heat(&capacities, initial), 1e-9)?;
    let mean = heat(&capacities, initial) / capacities.iter().sum::<f64>();
    last.iter()
        .try_for_each(|temperature| near(temperature.value(), mean, 1e-6))
}

pub(crate) fn a_fixed_temperature_is_held_and_the_rest_relax_to_it(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
    held: &[usize],
    dt: f64,
    steps: usize,
    stability: impl Stability<Model<B, 3>, Lumped>,
) -> Result<(), AssertionError> {
    let (_, history, rates) = ThermalConductionTransient::integrate(
        model,
        stability,
        Lumped,
        &Euler::default(),
        &times(dt, steps),
        initial.clone(),
        &(),
        &fixed_temperatures(held),
    )?;
    stays_held_and_relaxes(held, initial, &history, &rates)
}

fn stays_held_and_relaxes(
    held: &[usize],
    initial: &NodalTemperatures,
    history: &NodalTemperaturesHistory,
    rates: &NodalTemperatureRatesHistory,
) -> Result<(), AssertionError> {
    let target = initial[held[0]].value();
    history.iter().for_each(|temperatures| {
        held.iter()
            .for_each(|&node| assert_eq!(temperatures[node].value(), initial[node].value()))
    });
    rates.iter().for_each(|rates| {
        held.iter()
            .for_each(|&node| assert_eq!(rates[node].value(), 0.0))
    });
    history
        .iter()
        .last()
        .unwrap()
        .iter()
        .try_for_each(|temperature| near(temperature.value(), target, 1e-6))
}

fn solver() -> NewtonRaphson {
    NewtonRaphson {
        abs_tol: Tolerances {
            constraint: 1e-12,
            residual: 1e-6,
        },
        rel_tol: Some(Quantity::new(1e-12)),
        ..Default::default()
    }
}

fn run_implicit(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
    held: &[usize],
) -> (NodalTemperaturesHistory, NodalTemperatureRatesHistory) {
    let dt = 50.0 * time_scale_bound(model, initial);
    let (_, history, rates) = ThermalConductionImplicitTransient::integrate(
        model,
        Lumped,
        &BackwardEuler { dt },
        solver(),
        &times(dt, 200),
        initial.clone(),
        &(),
        &fixed_temperatures(held),
    )
    .unwrap();
    (history, rates)
}

pub(crate) fn an_insulated_body_conserves_its_heat_and_relaxes_at_many_times_the_explicit_limit(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
) -> Result<(), AssertionError> {
    let capacities = capacities_of(model);
    let (history, _) = run_implicit(model, initial, &[]);
    history.iter().try_for_each(|temperatures| {
        near(
            heat(&capacities, temperatures),
            heat(&capacities, initial),
            1e-9,
        )
    })?;
    let mean = heat(&capacities, initial) / capacities.iter().sum::<f64>();
    history
        .iter()
        .last()
        .unwrap()
        .iter()
        .try_for_each(|temperature| near(temperature.value(), mean, 1e-6))
}

pub(crate) fn a_fixed_temperature_is_held_and_the_rest_relax_to_it_implicitly(
    model: &Model<B, 3>,
    initial: &NodalTemperatures,
    held: &[usize],
) -> Result<(), AssertionError> {
    let (history, rates) = run_implicit(model, initial, held);
    stays_held_and_relaxes(held, initial, &history, &rates)
}

macro_rules! thermal_tests {
    (
        $model:path, $block:path, $reference:path, $capacity:path, $initial:path, $held:path,
        $step:path, $steps:expr, $stability:expr
    ) => {
        mod conduction {
            use super::*;
            use $crate::domain::nodal::block::thermal::test as shared;
            use $crate::math::assert::AssertionError;
            #[test]
            fn a_linear_temperature_field_has_its_gradient_at_every_particle()
            -> Result<(), AssertionError> {
                shared::a_linear_temperature_field_has_its_gradient_at_every_particle(
                    &$block(),
                    &$reference(),
                )
            }
            #[test]
            fn the_nodal_heating_is_the_potential_gradient() -> Result<(), AssertionError> {
                shared::the_nodal_heating_is_the_potential_gradient(&$model(), &$initial())
            }
            #[test]
            fn the_stiffness_is_the_symmetric_derivative_of_the_heating()
            -> Result<(), AssertionError> {
                shared::the_stiffness_is_the_symmetric_derivative_of_the_heating(
                    &$model(),
                    &$initial(),
                )
            }
            #[test]
            fn heat_is_conserved_and_a_uniform_temperature_does_not_flow()
            -> Result<(), AssertionError> {
                shared::heat_is_conserved_and_a_uniform_temperature_does_not_flow(
                    &$model(),
                    &$initial(),
                )
            }
            #[test]
            fn the_solver_pattern_covers_every_stored_stiffness() {
                shared::the_solver_pattern_covers_every_stored_stiffness(&$model(), &$initial())
            }
        }
        mod capacity {
            use super::*;
            use $crate::domain::nodal::block::thermal::test as shared;
            use $crate::math::assert::AssertionError;
            #[test]
            fn a_node_is_diffusive_across_its_neighbors_with_the_share_each_has_of_its_own_capacity()
             {
                shared::a_node_is_diffusive_across_its_neighbors_with_the_share_each_has_of_its_own_capacity(
                    $block,
                    &$reference(),
                )
            }
            #[test]
            fn the_nodal_capacities_total_the_volumetric_capacity_times_the_volume()
            -> Result<(), AssertionError> {
                shared::the_nodal_capacities_total_the_volumetric_capacity_times_the_volume(
                    $block,
                    &$reference(),
                    $capacity(),
                )
            }
            #[test]
            fn the_capacity_of_a_node_is_its_own_capacity_times_its_share_of_the_volume()
            -> Result<(), AssertionError> {
                shared::the_capacity_of_a_node_is_its_own_capacity_times_its_share_of_the_volume(
                    $block,
                    &$reference(),
                )
            }
        }
        mod time_scale {
            use super::*;
            use $crate::domain::nodal::block::thermal::test as shared;
            use $crate::math::assert::AssertionError;
            #[test]
            fn the_bound_does_not_pass_the_time_scale_of_the_system() {
                shared::the_bound_does_not_pass_the_time_scale_of_the_system(
                    &$model(),
                    &$initial(),
                )
            }
            #[test]
            fn the_bound_is_the_largest_row_sum_over_the_heat_capacity() -> Result<(), AssertionError> {
                shared::the_bound_is_the_largest_row_sum_over_the_heat_capacity(
                    &$model(),
                    &$initial(),
                )
            }
        }
        mod integrate {
            use super::*;
            use $crate::domain::nodal::block::thermal::test as shared;
            use $crate::math::assert::AssertionError;
            #[test]
            fn an_insulated_body_conserves_its_heat_and_relaxes_to_the_mean()
            -> Result<(), AssertionError> {
                let (model, initial) = ($model(), $initial());
                shared::an_insulated_body_conserves_its_heat_and_relaxes_to_the_mean(
                    &model,
                    &initial,
                    $step(&model, &initial),
                    $steps,
                    $stability,
                )
            }
            #[test]
            fn a_fixed_temperature_is_held_and_the_rest_relax_to_it() -> Result<(), AssertionError> {
                let (model, initial) = ($model(), $initial());
                shared::a_fixed_temperature_is_held_and_the_rest_relax_to_it(
                    &model,
                    &initial,
                    &$held(),
                    $step(&model, &initial),
                    $steps,
                    $stability,
                )
            }
        }
        mod integrate_implicit {
            use super::*;
            use $crate::domain::nodal::block::thermal::test as shared;
            use $crate::math::assert::AssertionError;
            #[test]
            fn an_insulated_body_conserves_its_heat_and_relaxes_at_many_times_the_explicit_limit()
            -> Result<(), AssertionError> {
                shared::an_insulated_body_conserves_its_heat_and_relaxes_at_many_times_the_explicit_limit(
                    &$model(),
                    &$initial(),
                )
            }
            #[test]
            fn a_fixed_temperature_is_held_and_the_rest_relax_to_it() -> Result<(), AssertionError> {
                shared::a_fixed_temperature_is_held_and_the_rest_relax_to_it_implicitly(
                    &$model(),
                    &$initial(),
                    &$held(),
                )
            }
        }
    };
}

#[cfg(feature = "cbm")]
mod cbm {
    use super::{B, time_scale_bound};
    use crate::{
        cbm::{Model, NodalReferenceCoordinates},
        constitutive::thermal::conduction::Fourier,
        domain::{nodal::block::Block, stability::Checked, thermal::NodalTemperatures},
        geometry::mesh::PrimitiveConnectivity,
        math::Quantity,
        units::{
            Density, PowerPerLengthTemperature, SpecificHeat, Temperature, VolumetricHeatCapacity,
        },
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

    fn block() -> Block<Fourier> {
        Block::<Fourier>::from((
            Fourier {
                thermal_conductivity: PowerPerLengthTemperature::watts_per_meter_kelvin(50.0),
            },
            connectivity(),
            &reference(),
        ))
    }

    fn capacity() -> Quantity<VolumetricHeatCapacity> {
        Density::kilograms_per_cubic_meter(7.8e3) * SpecificHeat::joules_per_kilogram_kelvin(450.0)
    }

    fn model() -> Model<B, 3> {
        (block().with_heat_capacity(capacity()), reference()).into()
    }

    fn initial() -> NodalTemperatures {
        [300.0, 500.0, 350.0, 420.0, 280.0]
            .map(Temperature::kelvin)
            .into()
    }

    fn held() -> Vec<usize> {
        vec![0]
    }

    fn step(model: &Model<B, 3>, initial: &NodalTemperatures) -> f64 {
        0.4 * time_scale_bound(model, initial)
    }

    thermal_tests!(
        model,
        block,
        reference,
        capacity,
        initial,
        held,
        step,
        4000,
        Checked {
            safety: 0.5,
            interval: 1,
        }
    );
}

#[cfg(feature = "sph")]
mod sph {
    use super::{B, time_scale_bound};
    use crate::{
        constitutive::thermal::conduction::Fourier,
        domain::{
            Model, NodalReferenceCoordinates,
            nodal::block::Block,
            sph::test::{reference as lattice, support, volumes},
            stability::Checked,
            thermal::NodalTemperatures,
        },
        math::Quantity,
        units::{
            Density, PowerPerLengthTemperature, SpecificHeat, Temperature, VolumetricHeatCapacity,
        },
    };

    const SIDE: usize = 4;
    const PARTICLES: usize = SIDE * SIDE * SIDE;

    fn reference() -> NodalReferenceCoordinates<3> {
        lattice(SIDE)
    }

    fn block() -> Block<Fourier> {
        Block::try_from((
            Fourier {
                thermal_conductivity: PowerPerLengthTemperature::watts_per_meter_kelvin(50.0),
            },
            &reference(),
            volumes(SIDE),
            support(),
        ))
        .unwrap()
    }

    fn capacity() -> Quantity<VolumetricHeatCapacity> {
        Density::kilograms_per_cubic_meter(7.8e3) * SpecificHeat::joules_per_kilogram_kelvin(450.0)
    }

    fn model() -> Model<B, 3> {
        (block().with_heat_capacity(capacity()), reference()).into()
    }

    fn initial() -> NodalTemperatures {
        (0..PARTICLES)
            .map(|particle| {
                Temperature::kelvin(if particle < SIDE * SIDE {
                    300.0
                } else {
                    200.0 + 20.0 * ((7 * particle) % 11) as f64
                })
            })
            .collect()
    }

    fn held() -> Vec<usize> {
        (0..SIDE * SIDE).collect()
    }

    fn step(model: &Model<B, 3>, initial: &NodalTemperatures) -> f64 {
        0.4 * time_scale_bound(model, initial)
    }

    thermal_tests!(
        model,
        block,
        reference,
        capacity,
        initial,
        held,
        step,
        3200,
        Checked {
            safety: 0.5,
            interval: 100,
        }
    );
}
