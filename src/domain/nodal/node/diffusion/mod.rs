use super::Node;
use crate::{
    constitutive::{
        ConstitutiveError,
        diffusion::{Diffusion, DiffusionFlux, DiffusionGradient, DiffusionTangent, Diffusive},
    },
    domain::diffusion::NodalFields,
    math::{Quantity, Reference, TensorRank1},
    units::{ReciprocalLength, UnitMul},
};

use crate::domain::item::diffusion::{
    DiffusionItem,
    projection::{force, stiffness},
};

pub type NodeStiffnesses<L> = Vec<Vec<Quantity<<L as Diffusive>::Stiffness>>>;

pub trait DiffusiveNode<L, const D: usize>
where
    L: Diffusive,
{
    fn gradient(&self, nodal_fields: &NodalFields<L>) -> TensorRank1<D, Reference, L::Gradient>;
}

impl<L, const D: usize> DiffusiveNode<L, D> for Node<D>
where
    L: Diffusive,
    ReciprocalLength: UnitMul<L::Field, Output = L::Gradient>,
{
    fn gradient(&self, nodal_fields: &NodalFields<L>) -> TensorRank1<D, Reference, L::Gradient> {
        self.neighbors()
            .iter()
            .zip(self.gradient_vectors())
            .map(|(&neighbor, gradient_vector)| gradient_vector * nodal_fields[neighbor])
            .sum()
    }
}

pub trait DiffusionNode<C, const D: usize>
where
    C: Diffusion<D>,
    Self: DiffusiveNode<C::Balance, D>
        + DiffusionItem<
            C,
            D,
            Fields = NodalFields<C::Balance>,
            Forces = Vec<Quantity<C::Balance>>,
            Stiffnesses = NodeStiffnesses<C::Balance>,
            Error = ConstitutiveError,
        >,
{
}

impl<T, C, const D: usize> DiffusionNode<C, D> for T
where
    C: Diffusion<D>,
    T: DiffusiveNode<C::Balance, D>
        + DiffusionItem<
            C,
            D,
            Fields = NodalFields<C::Balance>,
            Forces = Vec<Quantity<C::Balance>>,
            Stiffnesses = NodeStiffnesses<C::Balance>,
            Error = ConstitutiveError,
        >,
{
}

impl<C, const D: usize> DiffusionItem<C, D> for Node<D>
where
    C: Diffusion<D>,
    Self: DiffusiveNode<C::Balance, D>,
{
    type Fields = NodalFields<C::Balance>;
    type Forces = Vec<Quantity<C::Balance>>;
    type Stiffnesses = NodeStiffnesses<C::Balance>;
    type Error = ConstitutiveError;
    fn potential(
        &self,
        constitutive_model: &C,
        nodal_fields: &NodalFields<C::Balance>,
    ) -> Result<Quantity<<C::Balance as Diffusive>::Energy>, ConstitutiveError> {
        let gradient: DiffusionGradient<C, D> = self.gradient(nodal_fields);
        Ok(constitutive_model.potential(&gradient)? * self.volume)
    }
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_fields: &NodalFields<C::Balance>,
    ) -> Result<Vec<Quantity<C::Balance>>, ConstitutiveError> {
        let gradient: DiffusionGradient<C, D> = self.gradient(nodal_fields);
        let flux: DiffusionFlux<C, D> = constitutive_model.flux(&gradient)?;
        Ok(self
            .gradient_vectors()
            .iter()
            .map(|gradient_vector| force::<C::Balance, D>(&flux, gradient_vector, self.volume))
            .collect())
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_fields: &NodalFields<C::Balance>,
    ) -> Result<NodeStiffnesses<C::Balance>, ConstitutiveError> {
        let gradient: DiffusionGradient<C, D> = self.gradient(nodal_fields);
        let tangent: DiffusionTangent<C, D> = constitutive_model.tangent(&gradient)?;
        Ok(self
            .gradient_vectors()
            .iter()
            .map(|gradient_vector_a| {
                self.gradient_vectors()
                    .iter()
                    .map(|gradient_vector_b| {
                        stiffness::<C::Balance, D>(
                            &tangent,
                            gradient_vector_a,
                            gradient_vector_b,
                            self.volume,
                        )
                    })
                    .collect()
            })
            .collect())
    }
}
