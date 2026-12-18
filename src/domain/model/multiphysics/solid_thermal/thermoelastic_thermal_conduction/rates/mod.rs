use crate::{
    domain::{
        Blocks, ElementModelError, Model, NodalCoordinates, NodalVelocities,
        block::Elements,
        multiphysics::solid_thermal::{
            NodalForceSolidThermal, NodalForcesSolidThermal, NodalHeatingsSolidThermal,
            NodalStiffnessesSolidThermal,
        },
        thermal::{NodalStiffnessesThermal, NodalTemperatures, capacity::InertialHeatCapacity},
    },
    math::{Quantity, Tensor, TensorTuple},
    units::Rate,
};

pub(crate) fn add_heatings<const D: usize>(
    tangent: &mut NodalStiffnessesSolidThermal<D>,
    heatings: &NodalHeatingsSolidThermal<D>,
    velocity_rate: Quantity<Rate>,
) {
    heatings.iter().enumerate().for_each(|(a, row)| {
        row.entries().for_each(|(b, heating)| {
            tangent[a][b] += TensorTuple(
                TensorTuple(Default::default(), Default::default()),
                TensorTuple(heating.clone() * velocity_rate, Default::default()),
            )
        })
    });
}

pub(crate) fn add_capacities<const D: usize>(
    tangent: &mut NodalStiffnessesSolidThermal<D>,
    capacities: &impl InertialHeatCapacity,
    weight: Quantity<Rate>,
) {
    let mut capacitive = NodalStiffnessesThermal::zero(tangent.len());
    capacities.add_to_stiffnesses(weight, &mut capacitive);
    capacitive.iter().enumerate().for_each(|(a, row)| {
        row.entries().for_each(|(b, &stiffness)| {
            tangent[a][b] += TensorTuple(
                TensorTuple(Default::default(), Default::default()),
                TensorTuple(Default::default(), stiffness),
            )
        })
    });
}

pub trait ThermoelasticThermalConductionRateElements<const D: usize = 3>
where
    Self: Elements,
{
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_forces: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), ElementModelError>;
    fn nodal_forces(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<NodalForcesSolidThermal<D>, ElementModelError> {
        let mut nodal_forces = (0..nodal_coordinates.len())
            .map(|_| NodalForceSolidThermal::<D>::default())
            .collect();
        self.nodal_forces_into(
            nodal_coordinates,
            nodal_velocities,
            nodal_temperatures,
            &mut nodal_forces,
        )?;
        Ok(nodal_forces)
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_stiffnesses: &mut NodalStiffnessesSolidThermal<D>,
        nodal_heatings: &mut NodalHeatingsSolidThermal<D>,
    ) -> Result<(), ElementModelError>;
    fn nodal_stiffnesses(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<
        (
            NodalStiffnessesSolidThermal<D>,
            NodalHeatingsSolidThermal<D>,
        ),
        ElementModelError,
    > {
        let mut nodal_stiffnesses = NodalStiffnessesSolidThermal::zero(nodal_coordinates.len());
        let mut nodal_heatings = NodalHeatingsSolidThermal::zero(nodal_coordinates.len());
        self.nodal_stiffnesses_into(
            nodal_coordinates,
            nodal_velocities,
            nodal_temperatures,
            &mut nodal_stiffnesses,
            &mut nodal_heatings,
        )?;
        Ok((nodal_stiffnesses, nodal_heatings))
    }
}

impl<B, const D: usize> ThermoelasticThermalConductionRateElements<D> for Model<B, D>
where
    B: ThermoelasticThermalConductionRateElements<D>,
{
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_forces: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), ElementModelError> {
        self.blocks.nodal_forces_into(
            nodal_coordinates,
            nodal_velocities,
            nodal_temperatures,
            nodal_forces,
        )
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_stiffnesses: &mut NodalStiffnessesSolidThermal<D>,
        nodal_heatings: &mut NodalHeatingsSolidThermal<D>,
    ) -> Result<(), ElementModelError> {
        self.blocks.nodal_stiffnesses_into(
            nodal_coordinates,
            nodal_velocities,
            nodal_temperatures,
            nodal_stiffnesses,
            nodal_heatings,
        )
    }
}

impl<B1, B2, const D: usize> ThermoelasticThermalConductionRateElements<D> for Blocks<B1, B2>
where
    B1: ThermoelasticThermalConductionRateElements<D>,
    B2: ThermoelasticThermalConductionRateElements<D>,
{
    fn nodal_forces_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_forces: &mut NodalForcesSolidThermal<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_forces_into(
                nodal_coordinates,
                nodal_velocities,
                nodal_temperatures,
                nodal_forces,
            )
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_forces_into(
                nodal_coordinates,
                nodal_velocities,
                nodal_temperatures,
                nodal_forces,
            )
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
    fn nodal_stiffnesses_into(
        &self,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        nodal_temperatures: &NodalTemperatures,
        nodal_stiffnesses: &mut NodalStiffnessesSolidThermal<D>,
        nodal_heatings: &mut NodalHeatingsSolidThermal<D>,
    ) -> Result<(), ElementModelError> {
        self.0
            .nodal_stiffnesses_into(
                nodal_coordinates,
                nodal_velocities,
                nodal_temperatures,
                nodal_stiffnesses,
                nodal_heatings,
            )
            .map_err(|error| error.in_block(0))?;
        self.1
            .nodal_stiffnesses_into(
                nodal_coordinates,
                nodal_velocities,
                nodal_temperatures,
                nodal_stiffnesses,
                nodal_heatings,
            )
            .map_err(|error| error.in_block(self.0.number_of_blocks()))
    }
}
