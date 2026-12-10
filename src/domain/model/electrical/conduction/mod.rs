use crate::{
    domain::{
        ElementModelError, Model, ProvidesTangent,
        diffusion::{DiffusionElements, NodalForces, NodalStiffnesses},
        electrical::NodalPotentials,
    },
    units::Current,
};

pub type NodalCurrents = NodalForces<Current>;
pub type NodalConductances = NodalStiffnesses<Current>;

pub trait ElectricalConductionElements<const D: usize>
where
    Self: DiffusionElements<Current, D>,
{
}

impl<B, const D: usize> ElectricalConductionElements<D> for B where B: DiffusionElements<Current, D> {}

impl<B, const D: usize> ProvidesTangent<NodalPotentials, NodalConductances> for Model<B, D>
where
    B: ElectricalConductionElements<D>,
{
    fn provide_tangent(
        &self,
        nodal_potentials: &NodalPotentials,
    ) -> Result<NodalConductances, ElementModelError> {
        self.nodal_stiffnesses(nodal_potentials)
    }
}
