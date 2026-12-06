use crate::{
    domain::{
        ElementModelError, Model, ProvidesTangent,
        diffusion::DiffusionElements,
        electrical::{NodalPotentials, NodalStiffnessesElectrical},
    },
    units::Charge,
};

pub trait DielectricElements<const D: usize>
where
    Self: DiffusionElements<Charge, D>,
{
}

impl<B, const D: usize> DielectricElements<D> for B where B: DiffusionElements<Charge, D> {}

impl<B, const D: usize> ProvidesTangent<NodalPotentials, NodalStiffnessesElectrical> for Model<B, D>
where
    B: DielectricElements<D>,
{
    fn provide_tangent(
        &self,
        nodal_potentials: &NodalPotentials,
    ) -> Result<NodalStiffnessesElectrical, ElementModelError> {
        self.nodal_stiffnesses(nodal_potentials)
    }
}
