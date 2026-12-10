use crate::{
    constitutive::solid::hyperelastic::NeoHookean,
    domain::{
        density::DensityField,
        nodal::block::{Block, solid::density::NodalDensities},
        sph::{
            Kernel, ParticleError,
            test::{deformed, material, reference, support, volumes},
        },
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
    mechanics::ReferenceCoordinate,
    sph::{ElasticElements, Model},
    units::{Density, Mass, Volume},
};

const LEFT: Quantity<Density> = Density::kilograms_per_cubic_meter(1e3);
const RIGHT: Quantity<Density> = Density::kilograms_per_cubic_meter(3e3);
const SIDE: usize = 5;

fn particle() -> Quantity<Volume> {
    Quantity::new(1e-3)
}

fn field(coordinate: &ReferenceCoordinate) -> Quantity<Density> {
    if coordinate[0].value() < 0.25 {
        LEFT
    } else {
        RIGHT
    }
}

fn block_with<D>(
    density: D,
    kernel: Kernel,
) -> Block<NeoHookean, <D as DensityField>::Resolved<NodalDensities>>
where
    D: DensityField,
{
    Block::try_from((
        material(),
        density,
        &reference(SIDE),
        volumes(SIDE),
        support(),
        kernel,
    ))
    .unwrap()
}

#[test]
fn a_block_of_uniform_density_has_the_mass_of_its_volume() -> Result<(), AssertionError> {
    let volume = particle() * (SIDE * SIDE * SIDE) as f64;
    Assert::default().eq_within_tols(block_with(LEFT, Kernel::default()).mass(), &(LEFT * volume))
}

#[test]
fn a_block_has_the_mass_of_the_density_at_each_particle() -> Result<(), AssertionError> {
    let expected = LEFT * (particle() * 75.0) + RIGHT * (particle() * 50.0);
    Assert::default().eq_within_tols(block_with(field, Kernel::default()).mass(), &expected)
}

#[test]
fn the_lumped_masses_total_the_mass_of_the_block() -> Result<(), AssertionError> {
    [Kernel::WendlandC2, Kernel::CubicSpline]
        .iter()
        .try_for_each(|&kernel| {
            let block = block_with(field, kernel);
            let mass = block.mass();
            let model = Model::from((block, reference(SIDE)));
            let total: Quantity<Mass> = model.nodal_lumped_masses().iter().copied().sum();
            Assert::default().eq_within_tols(total, &mass)
        })
}

#[test]
fn the_kernel_defaults_with_a_density_too() -> Result<(), AssertionError> {
    let reference = reference(SIDE);
    let coordinates = deformed(&reference);
    let defaulted =
        Block::try_from((material(), LEFT, &reference, volumes(SIDE), support())).unwrap();
    let given = block_with(LEFT, Kernel::WendlandC2);
    Assert::default().eq_within_tols(
        &defaulted.nodal_forces(&coordinates)?,
        &given.nodal_forces(&coordinates)?,
    )
}

#[test]
fn the_kernel_is_the_one_that_was_given_with_a_density_too() -> Result<(), AssertionError> {
    let reference = reference(SIDE);
    let coordinates = deformed(&reference);
    let wendland = block_with(LEFT, Kernel::WendlandC2).nodal_forces(&coordinates)?;
    let spline = block_with(LEFT, Kernel::CubicSpline).nodal_forces(&coordinates)?;
    assert!(wendland != spline);
    Ok(())
}

#[test]
fn a_block_with_a_density_that_cannot_be_set_up_is_an_error() {
    let error = |volumes: Vec<Quantity<Volume>>, radius| {
        Block::try_from((material(), LEFT, &reference(SIDE), volumes, radius)).err()
    };
    assert_eq!(
        error(volumes(4), support()),
        Some(ParticleError::Lengths {
            coordinates: 125,
            volumes: 64
        })
    );
    assert_eq!(
        error(volumes(SIDE), Quantity::new(0.0)),
        Some(ParticleError::Radius)
    )
}

mod plane {
    use super::{LEFT, material};
    use crate::{
        domain::{
            NodalReferenceCoordinates,
            boundary::{LoadAt, Loads, Solid},
            nodal::block::Block,
        },
        math::{
            Current, Quantity, Tensor, TensorRank1,
            assert::{Assert, AssertionError},
        },
        mechanics::ReferenceCoordinate,
        sph::{Kernel, Lumped, Model, NodalForcesSolid, ParticleError},
        units::{Acceleration, Area, Length, Mass, Time},
    };

    const SIDE: usize = 5;
    const SPACING: f64 = 0.1;
    const THICKNESS: f64 = 0.5;

    type Plane = Block<
        crate::constitutive::solid::hyperelastic::NeoHookean,
        Quantity<crate::units::Density>,
        2,
    >;

    fn reference() -> NodalReferenceCoordinates<2> {
        (0..SIDE * SIDE)
            .map(|index| {
                ReferenceCoordinate::<2>::from([
                    (index % SIDE) as f64 * SPACING,
                    (index / SIDE) as f64 * SPACING,
                ])
            })
            .collect()
    }

    fn area() -> Quantity<Area> {
        Quantity::new(SPACING * SPACING)
    }

    fn thickness() -> Quantity<Length> {
        Quantity::new(THICKNESS)
    }

    fn block() -> Plane {
        Plane::try_from((
            material(),
            LEFT,
            &reference(),
            (vec![area(); SIDE * SIDE], thickness()),
            Quantity::new(2.5 * SPACING),
            Kernel::default(),
        ))
        .unwrap()
    }

    #[test]
    fn a_block_in_a_plane_has_the_mass_of_its_area_times_its_thickness()
    -> Result<(), AssertionError> {
        Assert::default().eq_within_tols(
            block().mass(),
            &(LEFT * (area() * thickness() * (SIDE * SIDE) as f64)),
        )
    }

    #[test]
    fn the_mass_of_a_plane_is_proportional_to_its_thickness() -> Result<(), AssertionError> {
        let block = |thickness: f64| {
            Plane::try_from((
                material(),
                LEFT,
                &reference(),
                (vec![area(); SIDE * SIDE], Quantity::new(thickness)),
                Quantity::new(2.5 * SPACING),
            ))
            .unwrap()
        };
        let (thin, thick) = (block(0.5), block(5.0));
        Assert::default().eq_within_tols(thick.mass(), &(10.0 * thin.mass()))
    }

    #[test]
    fn a_plane_needs_a_thickness_that_is_a_positive_number() {
        [0.0, -1.0, f64::NAN].iter().for_each(|&thickness| {
            assert_eq!(
                Plane::try_from((
                    material(),
                    LEFT,
                    &reference(),
                    (
                        vec![area(); SIDE * SIDE],
                        Quantity::<Length>::new(thickness)
                    ),
                    Quantity::new(2.5 * SPACING),
                ))
                .err(),
                Some(ParticleError::Thickness)
            )
        })
    }

    #[test]
    fn the_lumped_masses_of_a_plane_total_its_mass() -> Result<(), AssertionError> {
        let block = block();
        let mass = block.mass();
        let model = Model::<_, 2>::from((block, reference()));
        let total: Quantity<Mass> = model.nodal_lumped_masses().iter().copied().sum();
        Assert::default().eq_within_tols(total, &mass)
    }

    #[test]
    fn the_weight_of_a_plane_is_its_mass_times_the_acceleration() -> Result<(), AssertionError> {
        let block = block();
        let mass = block.mass();
        let model = Model::<_, 2>::from((block, reference()));
        let acceleration: TensorRank1<2, Current, Acceleration> = [0.0, -2.0].into();
        let weight = Loads::<Solid<2>>::new()
            .body_acceleration(&model, Lumped, &acceleration)
            .unwrap();
        let mut residual = NodalForcesSolid::<2>::zero(SIDE * SIDE);
        weight
            .subtract_at(
                Time::seconds(0.0),
                &vec![[0.0, 0.0]; SIDE * SIDE].into(),
                &mut residual,
            )
            .unwrap();
        let total: f64 = residual.iter().map(|force| force[1].value()).sum();
        Assert::default().eq_within_tols(total, &(2.0 * mass.value()))
    }
}

mod plane_conduction {
    use crate::{
        constitutive::thermal::conduction::Fourier,
        domain::{
            ElementModel, Model, NodalReferenceCoordinates,
            diffusion::DiffusionElements,
            nodal::{
                block::Block,
                node::{Node, thermal::ThermalNode},
            },
            sph::{Kernel, ParticleError},
            thermal::{NodalTemperatures, time_scale::ThermalTimeScaleElements},
        },
        math::{
            Quantity, Tensor,
            assert::{Assert, AssertionError},
        },
        mechanics::ReferenceCoordinate,
        units::{Area, Length, PowerPerLengthTemperature, Temperature, VolumetricHeatCapacity},
    };

    const SIDE: usize = 6;
    const SPACING: f64 = 0.1;

    type Plane = Block<Fourier, Quantity<VolumetricHeatCapacity>, 2>;

    fn reference() -> NodalReferenceCoordinates<2> {
        (0..SIDE * SIDE)
            .map(|index| {
                ReferenceCoordinate::<2>::from([
                    (index % SIDE) as f64 * SPACING,
                    (index / SIDE) as f64 * SPACING,
                ])
            })
            .collect()
    }

    fn volumes() -> (Vec<Quantity<Area>>, Quantity<Length>) {
        (
            vec![Quantity::new(SPACING * SPACING); SIDE * SIDE],
            Quantity::new(1.0),
        )
    }

    fn radius() -> Quantity<crate::units::Length> {
        Quantity::new(2.5 * SPACING)
    }

    fn fourier(conductivity: f64) -> Fourier {
        Fourier {
            thermal_conductivity: PowerPerLengthTemperature::watts_per_meter_kelvin(conductivity),
        }
    }

    fn model(conductivity: f64) -> Result<Model<Plane, 2>, ParticleError> {
        let reference = reference();
        let block: Plane = Block::<Fourier, _, 2>::try_from((
            fourier(conductivity),
            &reference,
            volumes(),
            radius(),
            Kernel::default(),
        ))?
        .with_heat_capacity(Quantity::<VolumetricHeatCapacity>::new(10.0));
        Ok(Model::from((block, reference)))
    }

    fn field(model: &Model<Plane, 2>, gradient: [f64; 2]) -> NodalTemperatures {
        model
            .coordinates()
            .iter()
            .map(|x| {
                Temperature::kelvin(300.0 + gradient[0] * x[0].value() + gradient[1] * x[1].value())
            })
            .collect()
    }

    #[test]
    fn a_linear_temperature_field_has_its_gradient_at_every_particle_in_a_plane()
    -> Result<(), AssertionError> {
        let gradient = [3.0, -2.0];
        let reference = reference();
        let nodes = Node::<2>::vec_from_particles(
            reference.as_slice(),
            &volumes(),
            radius(),
            Kernel::default(),
        )
        .unwrap();
        let field: NodalTemperatures = reference
            .iter()
            .map(|x| {
                Temperature::kelvin(300.0 + gradient[0] * x[0].value() + gradient[1] * x[1].value())
            })
            .collect();
        nodes.iter().try_for_each(|node| {
            let found = node.temperature_gradient(&field);
            (0..2).try_for_each(|i| {
                Assert {
                    abs_tol: 1e-9,
                    rel_tol: 0.0,
                    ..Assert::default()
                }
                .eq_within_tols(found[i].value(), &gradient[i])
            })
        })
    }

    #[test]
    fn the_heating_of_a_plane_sums_to_zero() -> Result<(), AssertionError> {
        let model = model(2.0).unwrap();
        let temperatures: NodalTemperatures = model
            .coordinates()
            .iter()
            .enumerate()
            .map(|(index, x)| {
                Temperature::kelvin(300.0 + x[0].value() * x[1].value() + (index % 3) as f64)
            })
            .collect();
        let heating = model.nodal_forces(&temperatures).unwrap();
        let total: f64 = heating.iter().map(|power| power.value()).sum();
        Assert {
            abs_tol: 1e-9,
            rel_tol: 0.0,
            ..Assert::default()
        }
        .eq_within_tols(total, &0.0)
    }

    #[test]
    fn the_time_scale_of_a_plane_is_inversely_proportional_to_the_conductivity()
    -> Result<(), AssertionError> {
        let scale = |conductivity: f64| {
            let model = model(conductivity).unwrap();
            let temperatures = field(&model, [1.0, 1.0]);
            model
                .fastest_diffusive_time_scale(model.coordinates(), &temperatures)
                .unwrap()
                .value()
        };
        let slow = scale(1.0);
        assert!(slow.is_finite() && slow > 0.0);
        Assert::default().eq_within_tols(slow, &(2.0 * scale(2.0)))
    }
}

mod plane_strain {
    use super::{LEFT, material};
    use crate::{
        constitutive::solid::{PlaneStrain, hyperelastic::NeoHookean},
        domain::{ElementModel, NodalReferenceCoordinates, nodal::block::Block},
        math::{
            Current, Quantity, Tensor, TensorRank1,
            assert::{Assert, AssertionError},
        },
        mechanics::ReferenceCoordinate,
        sph::{ElasticElements, Kernel, Model},
        units::{Area, Density, Length},
    };

    const SIDE: usize = 6;
    const SPACING: f64 = 0.1;

    type Plane = Block<PlaneStrain<NeoHookean>, Quantity<Density>, 2>;

    fn reference() -> NodalReferenceCoordinates<2> {
        (0..SIDE * SIDE)
            .map(|index| {
                ReferenceCoordinate::<2>::from([
                    (index % SIDE) as f64 * SPACING,
                    (index / SIDE) as f64 * SPACING,
                ])
            })
            .collect()
    }

    fn model() -> Model<Plane, 2> {
        let reference = reference();
        let block = Plane::try_from((
            PlaneStrain(material()),
            LEFT,
            &reference,
            (
                vec![Quantity::<Area>::new(SPACING * SPACING); SIDE * SIDE],
                Quantity::<Length>::new(0.5),
            ),
            Quantity::new(2.5 * SPACING),
            Kernel::default(),
        ))
        .unwrap();
        Model::from((block, reference))
    }

    fn mapped(
        model: &Model<Plane, 2>,
        matrix: [[f64; 2]; 2],
    ) -> crate::domain::NodalCoordinates<2> {
        model
            .coordinates()
            .iter()
            .map(|x| {
                TensorRank1::<2, Current, Length>::from([
                    matrix[0][0] * x[0].value() + matrix[0][1] * x[1].value(),
                    matrix[1][0] * x[0].value() + matrix[1][1] * x[1].value(),
                ])
            })
            .collect()
    }

    fn stretched(model: &Model<Plane, 2>) -> crate::domain::NodalCoordinates<2> {
        mapped(model, [[1.1, 0.2], [-0.1, 0.9]])
    }

    #[test]
    fn an_unstretched_plane_has_no_force() -> Result<(), AssertionError> {
        let model = model();
        model
            .nodal_forces(&mapped(&model, [[1.0, 0.0], [0.0, 1.0]]))
            .unwrap()
            .iter()
            .try_for_each(|force| {
                (0..2).try_for_each(|i| {
                    Assert {
                        abs_tol: 1e-9,
                        rel_tol: 0.0,
                        ..Assert::default()
                    }
                    .eq_within_tols(force[i].value(), &0.0)
                })
            })
    }

    #[test]
    fn the_forces_on_a_stretched_plane_sum_to_zero() -> Result<(), AssertionError> {
        let model = model();
        let forces = model.nodal_forces(&stretched(&model)).unwrap();
        (0..2).try_for_each(|i| {
            Assert {
                abs_tol: 1e-9,
                rel_tol: 0.0,
                ..Assert::default()
            }
            .eq_within_tols(
                forces.iter().map(|force| force[i].value()).sum::<f64>(),
                &0.0,
            )
        })
    }

    #[test]
    fn the_stiffnesses_of_a_plane_are_assembled_for_every_node() {
        let model = model();
        let stiffnesses = model.nodal_stiffnesses(&stretched(&model)).unwrap();
        assert_eq!(stiffnesses.len(), SIDE * SIDE)
    }
}
