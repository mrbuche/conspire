use crate::{
    domain::{
        ElementModelError, Model, ProvidesTangent,
        diffusion::DiffusionElements,
        thermal::{NodalStiffnessesThermal, NodalTemperatures},
    },
    units::Power,
};

pub trait ThermalConductionElements<const D: usize>
where
    Self: DiffusionElements<Power, D>,
{
}

impl<B, const D: usize> ThermalConductionElements<D> for B where B: DiffusionElements<Power, D> {}

impl<B, const D: usize> ProvidesTangent<NodalTemperatures, NodalStiffnessesThermal> for Model<B, D>
where
    B: ThermalConductionElements<D>,
{
    fn provide_tangent(
        &self,
        nodal_temperatures: &NodalTemperatures,
    ) -> Result<NodalStiffnessesThermal, ElementModelError> {
        self.nodal_stiffnesses(nodal_temperatures)
    }
}
