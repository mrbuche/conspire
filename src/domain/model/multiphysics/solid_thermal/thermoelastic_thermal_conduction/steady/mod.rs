use crate::{
    domain::{
        Blocks, ElementModel, ElementModelError, Model, NodalCoordinates, ProvidesTangent, Root,
        SolverFor,
        block::Elements,
        boundary::{Constrain, Load, LoadStiffness, NodalState},
        multiphysics::solid_thermal::{
            NodalForceSolidThermal, NodalForcesSolidThermal, NodalStatesSolidThermal,
            NodalStiffnessesSolidThermal, split_states,
        },
        thermal::NodalTemperatures,
    },
    math::{
        Tensor, TensorTuple,
        optimize::{Direct, NewtonRaphson, OptimizationError, RootFinding},
    },
};

pub trait ThermoelasticThermalConductionElements<const D: usize = 3>
where
    Self: Elements,
{
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_forces: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), ElementModelError>;
    fn nodal_forces(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<NodalForcesSolidThermal<D>, ElementModelError> {
        let mut nodal_forces = (0..nodal_coordinates.len())
            .map(|_| NodalForceSolidThermal::default())
            .collect();
        self.nodal_forces_into(nodal_coordinates, nodal_temperatures, &mut nodal_forces)?;
        Ok(nodal_forces)
    }
    fn nodal_reference_temperatures_into(&self, nodal_temperatures: &mut NodalTemperatures);
    fn nodal_reference_temperatures(&self, nodes: usize) -> NodalTemperatures {
        let mut nodal_temperatures = NodalTemperatures::zero(nodes);
        self.nodal_reference_temperatures_into(&mut nodal_temperatures);
        nodal_temperatures
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_stiffnesses: &mut NodalStiffnessesSolidThermal<D>,
    ) -> Result<(), ElementModelError>;
    fn nodal_stiffnesses(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<NodalStiffnessesSolidThermal<D>, ElementModelError> {
        let mut nodal_stiffnesses = NodalStiffnessesSolidThermal::zero(nodal_coordinates.len());
        self.nodal_stiffnesses_into(
            nodal_coordinates,
            nodal_temperatures,
            &mut nodal_stiffnesses,
        )?;
        Ok(nodal_stiffnesses)
    }
}

impl<B, const D: usize> ThermoelasticThermalConductionElements<D> for Model<B, D>
where
    B: ThermoelasticThermalConductionElements<D>,
{
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_forces: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), ElementModelError> {
        self.blocks
            .nodal_forces_into(nodal_coordinates, nodal_temperatures, nodal_forces)
    }
    fn nodal_reference_temperatures_into(&self, nodal_temperatures: &mut NodalTemperatures) {
        self.blocks
            .nodal_reference_temperatures_into(nodal_temperatures)
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_stiffnesses: &mut NodalStiffnessesSolidThermal<D>,
    ) -> Result<(), ElementModelError> {
        self.blocks
            .nodal_stiffnesses_into(nodal_coordinates, nodal_temperatures, nodal_stiffnesses)
    }
}

impl<B1, B2, const D: usize> ThermoelasticThermalConductionElements<D> for Blocks<B1, B2>
where
    B1: ThermoelasticThermalConductionElements<D>,
    B2: ThermoelasticThermalConductionElements<D>,
{
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_forces: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_forces_into(nodal_coordinates, nodal_temperatures, nodal_forces)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_forces_into(nodal_coordinates, nodal_temperatures, nodal_forces)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
    fn nodal_reference_temperatures_into(&self, nodal_temperatures: &mut NodalTemperatures) {
        self.0.nodal_reference_temperatures_into(nodal_temperatures);
        self.1.nodal_reference_temperatures_into(nodal_temperatures)
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_stiffnesses: &mut NodalStiffnessesSolidThermal<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_stiffnesses_into(nodal_coordinates, nodal_temperatures, nodal_stiffnesses)
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_stiffnesses_into(nodal_coordinates, nodal_temperatures, nodal_stiffnesses)
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
}

impl<B, S, const D: usize>
    SolverFor<Model<B, D>, NodalForcesSolidThermal<D>, NodalStiffnessesSolidThermal<D>>
    for NewtonRaphson<Direct, S>
where
    B: ThermoelasticThermalConductionElements<D>,
{
    type Tangent = NodalStiffnessesSolidThermal<D>;
    const SPARSE: bool = true;
}

impl<B, const D: usize> ProvidesTangent<NodalStatesSolidThermal<D>, NodalStiffnessesSolidThermal<D>>
    for Model<B, D>
where
    B: ThermoelasticThermalConductionElements<D>,
{
    fn provide_tangent(
        &self,
        nodal_states: &NodalStatesSolidThermal<D>,
    ) -> Result<NodalStiffnessesSolidThermal<D>, ElementModelError> {
        let (nodal_coordinates, nodal_temperatures) = split_states(nodal_states);
        self.nodal_stiffnesses(&nodal_coordinates, &nodal_temperatures)
    }
}

impl<B, const D: usize>
    Root<NodalForcesSolidThermal<D>, NodalStiffnessesSolidThermal<D>, NodalStatesSolidThermal<D>>
    for Model<B, D>
where
    B: ThermoelasticThermalConductionElements<D>,
{
    fn root<S>(
        &self,
        boundary_conditions: &impl Constrain<<NodalStatesSolidThermal<D> as NodalState>::Layout>,
        applied_loads: &(
             impl Load<NodalStatesSolidThermal<D>, NodalForcesSolidThermal<D>>
             + LoadStiffness<NodalStatesSolidThermal<D>, S::Tangent>
         ),
        solver: S,
    ) -> Result<NodalStatesSolidThermal<D>, OptimizationError>
    where
        S: SolverFor<Self, NodalForcesSolidThermal<D>, NodalStiffnessesSolidThermal<D>>
            + RootFinding<NodalForcesSolidThermal<D>, S::Tangent, NodalStatesSolidThermal<D>>,
        Self: ProvidesTangent<NodalStatesSolidThermal<D>, S::Tangent>,
    {
        let equality_constraint = boundary_conditions.constraint();
        let sparse = S::SPARSE.then(|| self.sparse_solver(&equality_constraint, D + 1, false));
        solver.root(
            |nodal_states: &NodalStatesSolidThermal<D>| {
                let (nodal_coordinates, nodal_temperatures) = split_states(nodal_states);
                let mut nodal_forces =
                    self.nodal_forces(&nodal_coordinates, &nodal_temperatures)?;
                applied_loads.subtract_from(nodal_states, &mut nodal_forces)?;
                Ok(nodal_forces)
            },
            |nodal_states: &NodalStatesSolidThermal<D>| {
                let mut tangent = self.provide_tangent(nodal_states)?;
                applied_loads.add_stiffness_to(nodal_states, &mut tangent)?;
                Ok(tangent)
            },
            NodalCoordinates::from(self.coordinates().clone())
                .into_iter()
                .zip(self.nodal_reference_temperatures(self.coordinates().len()))
                .map(|(nodal_coordinate, nodal_temperature)| {
                    TensorTuple(nodal_coordinate, nodal_temperature)
                })
                .collect(),
            equality_constraint,
            sparse,
        )
    }
}
