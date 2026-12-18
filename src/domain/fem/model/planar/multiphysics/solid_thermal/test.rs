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
        Model, NodalCoordinates, NodalReferenceCoordinates, Root,
        block::Block,
        boundary::{
            BoundaryConditions, Constrain, ConstrainAt, Displacement, Loads, SolidThermal,
            Temperature,
        },
        element::{linear::Wedge, planar::Triangle},
        multiphysics::solid_thermal::{
            NodalForcesSolidThermal, NodalStatesSolidThermal, NodalStiffnessesSolidThermal,
            thermoelastic_thermal_conduction::quasistatic::ThermoelasticThermalConductionQuasistatic,
        },
        solid::{Lumped, NodalForcesSolid},
    },
    math::{
        Quantity, Scalar, Tensor,
        assert::{Assert, AssertionError},
        integrate::BackwardEuler,
        optimize::{NewtonRaphson, Tolerances},
    },
    units::{
        Area, Length, PowerDensity, PowerPerAreaTemperature, Stress,
        Temperature as TemperatureUnit, Time, VolumetricHeatCapacity,
    },
};

const THICKNESS: Scalar = 0.3;
const HOT: Scalar = 100.05;
const HEAT_CAPACITY: Scalar = 1.0;
const HEATING_RATE: Scalar = 0.05;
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
