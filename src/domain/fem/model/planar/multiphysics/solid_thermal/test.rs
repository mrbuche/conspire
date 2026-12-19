use crate::{
    constitutive::{
        multiphysics::Canonical,
        solid::{
            PlaneStrain,
            thermoelastic::{
                AlmansiHamel,
                test::{
                    BULK_MODULUS, COEFFICIENT_OF_THERMAL_EXPANSION, REFERENCE_TEMPERATURE,
                    SHEAR_MODULUS,
                },
            },
        },
        thermal::{
            conduction::{Fourier, test::THERMAL_CONDUCTIVITY},
            convection::Newton,
        },
    },
    domain::density::NoDensity,
    domain::thermal::NodalTemperatures,
    fem::{
        Model, NodalCoordinates, NodalReferenceCoordinates, NodalVelocities, Root,
        block::Block,
        boundary::{
            BoundaryConditions, Constrain, ConstrainAt, Displacement, Loads, SolidThermal,
            Temperature,
        },
        element::{linear::Wedge, planar::Triangle},
        multiphysics::solid_thermal::{
            NodalForcesSolidThermal, NodalStatesSolidThermal, NodalStiffnessesSolidThermal,
            thermoelastic_thermal_conduction::dynamics::{
                ThermoelasticThermalConductionDynamics,
                implicit::ThermoelasticThermalConductionImplicitDynamics,
                time_scale::ThermoelasticThermalConductionTimeScaleElements,
            },
            thermoelastic_thermal_conduction::quasistatic::ThermoelasticThermalConductionQuasistatic,
            thermoelastic_thermal_conduction::rates::ThermoelasticThermalConductionRateElements,
        },
        solid::{Lumped, NodalForcesSolid, Unchecked},
    },
    math::{
        Quantity, Scalar, Tensor,
        assert::{Assert, AssertionError},
        integrate::{BackwardEuler, DormandPrinceFixedStep, Newmark},
        optimize::{NewtonRaphson, Tolerances},
    },
    units::{
        Area, Density, Length, PowerDensity, PowerPerAreaTemperature, Stress,
        Temperature as TemperatureUnit, Time, VolumetricHeatCapacity,
    },
};

const THICKNESS: Scalar = 0.3;
const HOT: Scalar = 100.05;
const HEAT_CAPACITY: Scalar = 1.0;
const HEATING_RATE: Scalar = 0.05;
const DENSITY: Scalar = 2.0;
const SQUARE: [[Scalar; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
const TRIANGLES: [[usize; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
const WEDGES: [[usize; 6]; 2] = [[0, 1, 2, 4, 5, 6], [0, 2, 3, 4, 6, 7]];

type Coupled2 = Canonical<PlaneStrain<AlmansiHamel>, Fourier>;
type Coupled3 = Canonical<AlmansiHamel, Fourier>;
type Planar = Block<Coupled2, Triangle, 1, 2, 3, 3>;
type Extruded = Block<Coupled3, Wedge, 6, 3, 6, 6>;
type PlanarCapacitive =
    Block<Coupled2, Triangle, 1, 2, 3, 3, NoDensity, Quantity<VolumetricHeatCapacity>>;
type ExtrudedCapacitive =
    Block<Coupled3, Wedge, 6, 3, 6, 6, NoDensity, Quantity<VolumetricHeatCapacity>>;

fn material() -> AlmansiHamel {
    AlmansiHamel {
        bulk_modulus: BULK_MODULUS,
        shear_modulus: SHEAR_MODULUS,
        coefficient_of_thermal_expansion: COEFFICIENT_OF_THERMAL_EXPANSION,
        reference_temperature: REFERENCE_TEMPERATURE,
    }
}

fn conduction() -> Fourier {
    Fourier {
        thermal_conductivity: THERMAL_CONDUCTIVITY,
    }
}

fn plane() -> NodalReferenceCoordinates<2> {
    SQUARE.into()
}

fn space() -> NodalReferenceCoordinates<3> {
    SQUARE
        .map(|[x, y]| [x, y, 0.0])
        .into_iter()
        .chain(SQUARE.map(|[x, y]| [x, y, THICKNESS]))
        .collect::<Vec<_>>()
        .into()
}

fn planar() -> Model<Planar, 2> {
    (
        Block::from((
            Canonical::from((PlaneStrain(material()), conduction())),
            TRIANGLES.to_vec(),
            &plane(),
            Quantity::<Length>::new(THICKNESS),
        )),
        plane(),
    )
        .into()
}

fn extruded() -> Model<Extruded, 3> {
    (
        Block::from((
            Canonical::from((material(), conduction())),
            WEDGES.to_vec(),
            &space(),
        )),
        space(),
    )
        .into()
}

fn tolerance() -> Assert {
    Assert {
        abs_tol: 1e-8,
        rel_tol: 1e-8,
        ..Default::default()
    }
}

fn held_in_the_plane() -> impl Constrain<SolidThermal<2>> {
    BoundaryConditions::new()
        .fix_node(Displacement::<0>, 0)
        .fix_node(Displacement::<0>, 3)
        .fix_node(Displacement::<1>, 0)
        .prescribe_nodes(Temperature, [0, 3], Quantity::<TemperatureUnit>::new(HOT))
        .prescribe_nodes(
            Temperature,
            [1, 2],
            Quantity::<TemperatureUnit>::new(REFERENCE_TEMPERATURE.value()),
        )
}

fn held_in_space() -> impl Constrain<SolidThermal<3>> {
    BoundaryConditions::new()
        .fix_node(Displacement::<2>, 0)
        .fix_node(Displacement::<2>, 1)
        .fix_node(Displacement::<2>, 2)
        .fix_node(Displacement::<2>, 3)
        .fix_node(Displacement::<2>, 4)
        .fix_node(Displacement::<2>, 5)
        .fix_node(Displacement::<2>, 6)
        .fix_node(Displacement::<2>, 7)
        .fix_node(Displacement::<0>, 0)
        .fix_node(Displacement::<0>, 3)
        .fix_node(Displacement::<0>, 4)
        .fix_node(Displacement::<0>, 7)
        .fix_node(Displacement::<1>, 0)
        .fix_node(Displacement::<1>, 4)
        .prescribe_nodes(
            Temperature,
            [0, 3, 4, 7],
            Quantity::<TemperatureUnit>::new(HOT),
        )
        .prescribe_nodes(
            Temperature,
            [1, 2, 5, 6],
            Quantity::<TemperatureUnit>::new(REFERENCE_TEMPERATURE.value()),
        )
}

fn agree(
    planar: &NodalStatesSolidThermal<2>,
    extruded: &NodalStatesSolidThermal<3>,
) -> Result<(), AssertionError> {
    assert_eq!(planar.len() * 2, extruded.len());
    planar.iter().enumerate().try_for_each(|(node, state)| {
        [node, node + planar.len()]
            .into_iter()
            .try_for_each(|layer| {
                (0..2).try_for_each(|i| {
                    tolerance().eq_within_tols(state.0[i], &extruded[layer].0[i])
                })?;
                tolerance().eq_within_tols(state.1, &extruded[layer].1)
            })
    })
}

#[test]
fn a_steady_solve_in_the_plane_is_the_extruded_solve() -> Result<(), AssertionError> {
    let mut forces = [[0.0; 2]; 4];
    forces[2][0] = 1e-3;
    let loads_in_the_plane = Loads::<SolidThermal<2>>::new()
        .nodal_forces(&plane(), NodalForcesSolid::from(forces))
        .unwrap();
    let mut forces = [[0.0; 3]; 8];
    forces[2][0] = 0.5e-3;
    forces[6][0] = 0.5e-3;
    let loads_in_space = Loads::<SolidThermal<3>>::new()
        .nodal_forces(&space(), NodalForcesSolid::from(forces))
        .unwrap();
    let in_the_plane = <Model<Planar, 2> as Root<
        NodalForcesSolidThermal<2>,
        NodalStiffnessesSolidThermal<2>,
        NodalStatesSolidThermal<2>,
    >>::root(
        &planar(),
        &held_in_the_plane(),
        &loads_in_the_plane,
        NewtonRaphson::default(),
    )
    .unwrap();
    let in_space = <Model<Extruded, 3> as Root<
        NodalForcesSolidThermal,
        NodalStiffnessesSolidThermal,
        NodalStatesSolidThermal,
    >>::root(
        &extruded(),
        &held_in_space(),
        &loads_in_space,
        NewtonRaphson::default(),
    )
    .unwrap();
    assert!((in_the_plane[2].0[0].value() - SQUARE[2][0]).abs() > 1e-6);
    assert!(in_the_plane[1].1.value() < in_the_plane[0].1.value());
    agree(&in_the_plane, &in_space)
}

fn heat_capacity() -> Quantity<VolumetricHeatCapacity> {
    Stress::pascals(HEAT_CAPACITY) / TemperatureUnit::kelvin(1.0)
}

fn planar_capacitive() -> Model<PlanarCapacitive, 2> {
    (
        Planar::from((
            Canonical::from((PlaneStrain(material()), conduction())),
            TRIANGLES.to_vec(),
            &plane(),
            Quantity::<Length>::new(THICKNESS),
        ))
        .with_heat_capacity(heat_capacity()),
        plane(),
    )
        .into()
}

fn extruded_capacitive() -> Model<ExtrudedCapacitive, 3> {
    (
        Extruded::from((
            Canonical::from((material(), conduction())),
            WEDGES.to_vec(),
            &space(),
        ))
        .with_heat_capacity(heat_capacity()),
        space(),
    )
        .into()
}

fn ramp(time: Quantity<Time>) -> Quantity<TemperatureUnit> {
    TemperatureUnit::kelvin(REFERENCE_TEMPERATURE.value() + 0.02 + HEATING_RATE * time.value())
}

fn solver() -> NewtonRaphson {
    NewtonRaphson {
        abs_tol: Tolerances {
            constraint: 1e-12,
            residual: 1e-9,
        },
        max_steps: 25,
        ..Default::default()
    }
}

fn times() -> Vec<Quantity<Time>> {
    (0..=4)
        .map(|step| Time::seconds(0.25 * step as Scalar))
        .collect()
}

#[test]
fn a_quasistatic_solve_in_the_plane_is_the_extruded_solve() -> Result<(), AssertionError> {
    let in_the_plane = BoundaryConditions::new()
        .fix_node(Displacement::<0>, 0)
        .fix_node(Displacement::<0>, 3)
        .fix_node(Displacement::<1>, 0)
        .fix_nodes(Temperature, [1, 2])
        .prescribe_nodes_with(Temperature, [0, 3], ramp);
    let in_space = BoundaryConditions::new()
        .fix_node(Displacement::<2>, 0)
        .fix_node(Displacement::<2>, 1)
        .fix_node(Displacement::<2>, 2)
        .fix_node(Displacement::<2>, 3)
        .fix_node(Displacement::<2>, 4)
        .fix_node(Displacement::<2>, 5)
        .fix_node(Displacement::<2>, 6)
        .fix_node(Displacement::<2>, 7)
        .fix_node(Displacement::<0>, 0)
        .fix_node(Displacement::<0>, 3)
        .fix_node(Displacement::<0>, 4)
        .fix_node(Displacement::<0>, 7)
        .fix_node(Displacement::<1>, 0)
        .fix_node(Displacement::<1>, 4)
        .fix_nodes(Temperature, [1, 2, 5, 6])
        .prescribe_nodes_with(Temperature, [0, 3, 4, 7], ramp);
    let initial = |nodes: usize| {
        (0..nodes)
            .map(|_| REFERENCE_TEMPERATURE)
            .collect::<NodalTemperatures>()
    };
    let (_, coordinates_in_the_plane, _, temperatures_in_the_plane, _) =
        ThermoelasticThermalConductionQuasistatic::integrate(
            &planar_capacitive(),
            Lumped,
            &BackwardEuler::default(),
            solver(),
            &times(),
            (NodalCoordinates::from(plane()), initial(4)),
            &(),
            &in_the_plane,
        )
        .unwrap();
    let (_, coordinates_in_space, _, temperatures_in_space, _) =
        ThermoelasticThermalConductionQuasistatic::integrate(
            &extruded_capacitive(),
            Lumped,
            &BackwardEuler::default(),
            solver(),
            &times(),
            (NodalCoordinates::from(space()), initial(8)),
            &(),
            &in_space,
        )
        .unwrap();
    let last = times().len() - 1;
    assert_eq!(coordinates_in_the_plane.len(), times().len());
    assert!(temperatures_in_the_plane[last][0].value() > REFERENCE_TEMPERATURE.value() + 1e-3);
    assert!((coordinates_in_the_plane[last][1][0].value() - SQUARE[1][0]).abs() > 1e-6);
    (0..times().len()).try_for_each(|step| {
        (0..4).try_for_each(|node| {
            [node, node + 4].into_iter().try_for_each(|layer| {
                (0..2).try_for_each(|i| {
                    tolerance().eq_within_tols(
                        coordinates_in_the_plane[step][node][i],
                        &coordinates_in_space[step][layer][i],
                    )
                })?;
                tolerance().eq_within_tols(
                    temperatures_in_the_plane[step][node],
                    &temperatures_in_space[step][layer],
                )
            })
        })
    })
}

#[test]
fn heat_sources_and_surfaces_in_the_plane_are_those_in_space() -> Result<(), AssertionError> {
    let area = Quantity::<Area>::new(0.5 * THICKNESS);
    let convection = Newton {
        coefficient: Quantity::<PowerPerAreaTemperature>::new(4.0),
        ambient: Quantity::<TemperatureUnit>::new(REFERENCE_TEMPERATURE.value()),
    };
    let density = Quantity::<PowerDensity>::new(0.2);
    let loads_in_the_plane = Loads::<SolidThermal<2>>::new()
        .source_density(&planar().nodal_volumes(), density)
        .with_surface(
            vec![Quantity::new(0.0), area, area, Quantity::new(0.0)],
            convection.clone(),
        );
    let loads_in_space = Loads::<SolidThermal<3>>::new()
        .source_density(&extruded().nodal_volumes(), density)
        .with_surface(
            [0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0]
                .map(|share| Quantity::<Area>::new(share * 0.5 * THICKNESS))
                .to_vec(),
            convection,
        );
    let heated = BoundaryConditions::new()
        .fix_node(Displacement::<0>, 0)
        .fix_node(Displacement::<0>, 3)
        .fix_node(Displacement::<1>, 0)
        .prescribe_nodes(
            Temperature,
            [0, 3],
            Quantity::<TemperatureUnit>::new(REFERENCE_TEMPERATURE.value()),
        );
    let heated_in_space = BoundaryConditions::new()
        .fix_node(Displacement::<2>, 0)
        .fix_node(Displacement::<2>, 1)
        .fix_node(Displacement::<2>, 2)
        .fix_node(Displacement::<2>, 3)
        .fix_node(Displacement::<2>, 4)
        .fix_node(Displacement::<2>, 5)
        .fix_node(Displacement::<2>, 6)
        .fix_node(Displacement::<2>, 7)
        .fix_node(Displacement::<0>, 0)
        .fix_node(Displacement::<0>, 3)
        .fix_node(Displacement::<0>, 4)
        .fix_node(Displacement::<0>, 7)
        .fix_node(Displacement::<1>, 0)
        .fix_node(Displacement::<1>, 4)
        .prescribe_nodes(
            Temperature,
            [0, 3, 4, 7],
            Quantity::<TemperatureUnit>::new(REFERENCE_TEMPERATURE.value()),
        );
    let in_the_plane = <Model<Planar, 2> as Root<
        NodalForcesSolidThermal<2>,
        NodalStiffnessesSolidThermal<2>,
        NodalStatesSolidThermal<2>,
    >>::root(
        &planar(),
        &heated,
        &loads_in_the_plane,
        NewtonRaphson::default(),
    )
    .unwrap();
    let in_space = <Model<Extruded, 3> as Root<
        NodalForcesSolidThermal,
        NodalStiffnessesSolidThermal,
        NodalStatesSolidThermal,
    >>::root(
        &extruded(),
        &heated_in_space,
        &loads_in_space,
        NewtonRaphson::default(),
    )
    .unwrap();
    let without_the_surface = <Model<Planar, 2> as Root<
        NodalForcesSolidThermal<2>,
        NodalStiffnessesSolidThermal<2>,
        NodalStatesSolidThermal<2>,
    >>::root(
        &planar(),
        &heated,
        &Loads::<SolidThermal<2>>::new().source_density(&planar().nodal_volumes(), density),
        NewtonRaphson::default(),
    )
    .unwrap();
    assert!(in_the_plane[1].1.value() > REFERENCE_TEMPERATURE.value() + 1e-3);
    assert!(in_the_plane[1].1.value() < without_the_surface[1].1.value() - 1e-3);
    agree(&in_the_plane, &in_space)
}

type PlanarMassive =
    Block<Coupled2, Triangle, 1, 2, 3, 3, Quantity<Density>, Quantity<VolumetricHeatCapacity>>;
type ExtrudedMassive =
    Block<Coupled3, Wedge, 6, 3, 6, 6, Quantity<Density>, Quantity<VolumetricHeatCapacity>>;

fn planar_massive(
    triangles: &[[usize; 3]],
    coordinates: NodalReferenceCoordinates<2>,
) -> Model<PlanarMassive, 2> {
    (
        Planar::from((
            Canonical::from((PlaneStrain(material()), conduction())),
            triangles.to_vec(),
            &coordinates,
            Quantity::<Length>::new(THICKNESS),
        ))
        .with_density(Quantity::<Density>::new(DENSITY))
        .with_heat_capacity(heat_capacity()),
        coordinates,
    )
        .into()
}

fn extruded_massive() -> Model<ExtrudedMassive, 3> {
    (
        Extruded::from((
            Canonical::from((material(), conduction())),
            WEDGES.to_vec(),
            &space(),
        ))
        .with_density(Quantity::<Density>::new(DENSITY))
        .with_heat_capacity(heat_capacity()),
        space(),
    )
        .into()
}

fn stretching(x: Scalar, y: Scalar) -> [Scalar; 2] {
    [0.001 * x + 0.0005 * y, -0.0005 * x + 0.0003 * y]
}

fn moving_in_the_plane() -> impl ConstrainAt<SolidThermal<2>> {
    BoundaryConditions::new()
        .fix_node(Displacement::<0>, 0)
        .fix_node(Displacement::<0>, 3)
        .fix_node(Displacement::<1>, 0)
}

fn moving_in_space() -> impl ConstrainAt<SolidThermal<3>> {
    BoundaryConditions::new()
        .fix_node(Displacement::<2>, 0)
        .fix_node(Displacement::<2>, 1)
        .fix_node(Displacement::<2>, 2)
        .fix_node(Displacement::<2>, 3)
        .fix_node(Displacement::<2>, 4)
        .fix_node(Displacement::<2>, 5)
        .fix_node(Displacement::<2>, 6)
        .fix_node(Displacement::<2>, 7)
        .fix_node(Displacement::<0>, 0)
        .fix_node(Displacement::<0>, 3)
        .fix_node(Displacement::<0>, 4)
        .fix_node(Displacement::<0>, 7)
        .fix_node(Displacement::<1>, 0)
        .fix_node(Displacement::<1>, 4)
}

fn velocities_in_the_plane() -> NodalVelocities<2> {
    SQUARE.map(|[x, y]| stretching(x, y)).into()
}

fn velocities_in_space() -> NodalVelocities<3> {
    SQUARE
        .map(|[x, y]| {
            let [u, v] = stretching(x, y);
            [u, v, 0.0]
        })
        .into_iter()
        .cycle()
        .take(8)
        .collect::<Vec<_>>()
        .into()
}

fn dynamic_times() -> Vec<Quantity<Time>> {
    (0..=10)
        .map(|step| Time::seconds(0.0005 * step as Scalar))
        .collect()
}

fn initial_temperatures(nodes: usize) -> NodalTemperatures {
    (0..nodes).map(|_| REFERENCE_TEMPERATURE).collect()
}

fn agree_in_motion(
    planar: (&NodalCoordinates<2>, &NodalTemperatures),
    extruded: (&NodalCoordinates<3>, &NodalTemperatures),
) -> Result<(), AssertionError> {
    (0..4).try_for_each(|node| {
        [node, node + 4].into_iter().try_for_each(|layer| {
            (0..2).try_for_each(|i| {
                tolerance().eq_within_tols(planar.0[node][i], &extruded.0[layer][i])
            })?;
            tolerance().eq_within_tols(planar.1[node], &extruded.1[layer])
        })
    })
}

#[test]
fn an_explicit_run_in_the_plane_is_the_extruded_run() -> Result<(), AssertionError> {
    let (_, in_the_plane, _, _, temperatures, _) =
        ThermoelasticThermalConductionDynamics::integrate(
            &planar_massive(&TRIANGLES, plane()),
            Unchecked,
            Lumped,
            Lumped,
            &DormandPrinceFixedStep::default(),
            &dynamic_times(),
            (NodalCoordinates::from(plane()), velocities_in_the_plane()),
            initial_temperatures(4),
            &(),
            &moving_in_the_plane(),
        )
        .unwrap();
    let (_, in_space, _, _, spatial_temperatures, _) =
        ThermoelasticThermalConductionDynamics::integrate(
            &extruded_massive(),
            Unchecked,
            Lumped,
            Lumped,
            &DormandPrinceFixedStep::default(),
            &dynamic_times(),
            (NodalCoordinates::from(space()), velocities_in_space()),
            initial_temperatures(8),
            &(),
            &moving_in_space(),
        )
        .unwrap();
    let last = dynamic_times().len() - 1;
    assert!((in_the_plane[last][2][0].value() - SQUARE[2][0]).abs() > 1e-6);
    assert!(temperatures[last][3].value() < REFERENCE_TEMPERATURE.value() - 1e-4);
    (0..=last).try_for_each(|step| {
        agree_in_motion(
            (&in_the_plane[step], &temperatures[step]),
            (&in_space[step], &spatial_temperatures[step]),
        )
    })
}

#[test]
fn an_implicit_run_in_the_plane_is_the_extruded_run() -> Result<(), AssertionError> {
    let (_, in_the_plane, _, _, temperatures, _) =
        ThermoelasticThermalConductionImplicitDynamics::integrate(
            &planar_massive(&TRIANGLES, plane()),
            Lumped,
            Lumped,
            &Newmark::default(),
            solver(),
            &dynamic_times(),
            (NodalCoordinates::from(plane()), velocities_in_the_plane()),
            initial_temperatures(4),
            &(),
            &moving_in_the_plane(),
        )
        .unwrap();
    let (_, in_space, _, _, spatial_temperatures, _) =
        ThermoelasticThermalConductionImplicitDynamics::integrate(
            &extruded_massive(),
            Lumped,
            Lumped,
            &Newmark::default(),
            solver(),
            &dynamic_times(),
            (NodalCoordinates::from(space()), velocities_in_space()),
            initial_temperatures(8),
            &(),
            &moving_in_space(),
        )
        .unwrap();
    let last = dynamic_times().len() - 1;
    assert!((in_the_plane[last][2][0].value() - SQUARE[2][0]).abs() > 1e-6);
    assert!(temperatures[last][3].value() < REFERENCE_TEMPERATURE.value() - 1e-4);
    (0..=last).try_for_each(|step| {
        agree_in_motion(
            (&in_the_plane[step], &temperatures[step]),
            (&in_space[step], &spatial_temperatures[step]),
        )
    })
}

#[test]
fn the_wave_time_scale_of_a_triangle_is_that_of_its_stiffness_and_mass()
-> Result<(), AssertionError> {
    let corners: [[Scalar; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let reference = NodalReferenceCoordinates::<2>::from(corners);
    let model = planar_massive(&[[0, 1, 2]], reference.clone());
    let temperatures = initial_temperatures(3);
    let at_rest = NodalVelocities::<2>::zero(3);
    let step = 1e-6;
    let force = |shifted: &NodalCoordinates<2>| -> Vec<Scalar> {
        model
            .nodal_forces(shifted, &at_rest, &temperatures)
            .unwrap()
            .iter()
            .flat_map(|force| (0..2).map(|i| force.0[i].value()).collect::<Vec<_>>())
            .collect()
    };
    let stiffness: Vec<Vec<Scalar>> = (0..6)
        .map(|column| {
            let shift = |sign: Scalar| {
                let mut shifted = reference.clone();
                shifted[column / 2][column % 2] += Length::meters(sign * step);
                force(&NodalCoordinates::from(shifted))
            };
            shift(1.0)
                .iter()
                .zip(shift(-1.0))
                .map(|(plus, minus)| (plus - minus) / (2.0 * step))
                .collect()
        })
        .collect();
    let mass = DENSITY * 0.5 * THICKNESS / 3.0;
    let mut vector = vec![1.0; 6];
    let mut eigenvalue = 0.0;
    for _ in 0..10_000 {
        let product: Vec<Scalar> = (0..6)
            .map(|row| {
                (0..6)
                    .map(|column| stiffness[column][row] * vector[column])
                    .sum::<Scalar>()
                    / mass
            })
            .collect();
        let norm = product
            .iter()
            .map(|value| value * value)
            .sum::<Scalar>()
            .sqrt();
        eigenvalue = norm
            / vector
                .iter()
                .map(|value| value * value)
                .sum::<Scalar>()
                .sqrt();
        vector = product.iter().map(|value| value / norm).collect();
    }
    let (wave, diffusion) = model
        .fastest_time_scales(
            &reference,
            &NodalCoordinates::from(reference.clone()),
            &temperatures,
        )
        .unwrap();
    tolerance().eq_within_tols(wave.value(), &(1.0 / eigenvalue.sqrt()))?;
    assert!(diffusion.value().is_finite() && diffusion.value() > 0.0);
    Ok(())
}
