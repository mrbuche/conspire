use crate::{
    constitutive::diffusion::{Diffusion, Diffusive},
    domain::diffusion::NodalFields,
    math::{ContractWith, Quantity, Tensor, TensorArray, TensorRank1, TensorVector},
    units::{ReciprocalLength, UnitMul},
    vem::element::{
        Element, VirtualElement, VirtualElementError, diffusion::DiffusiveVirtualElement,
    },
};

pub type ElementNodalForces<L> = TensorVector<Quantity<L>>;
pub type ElementNodalStiffnesses<L> =
    TensorVector<TensorVector<Quantity<<L as Diffusive>::Stiffness>>>;

pub trait DiffusionVirtualElement<C>
where
    C: Diffusion,
    Self: DiffusiveVirtualElement<C::Balance>,
{
    fn potential(
        &self,
        constitutive_model: &C,
        nodal_fields: &NodalFields<C::Balance>,
    ) -> Result<Quantity<<C::Balance as Diffusive>::Energy>, VirtualElementError>;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_fields: &NodalFields<C::Balance>,
    ) -> Result<ElementNodalForces<C::Balance>, VirtualElementError>;
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_fields: &NodalFields<C::Balance>,
    ) -> Result<ElementNodalStiffnesses<C::Balance>, VirtualElementError>;
}

impl<C> DiffusionVirtualElement<C> for Element
where
    C: Diffusion,
    ReciprocalLength:
        UnitMul<<C::Balance as Diffusive>::Field, Output = <C::Balance as Diffusive>::Gradient>,
{
    fn potential(
        &self,
        constitutive_model: &C,
        nodal_fields: &NodalFields<C::Balance>,
    ) -> Result<Quantity<<C::Balance as Diffusive>::Energy>, VirtualElementError> {
        let projected = constitutive_model.potential(
            &DiffusiveVirtualElement::<C::Balance>::gradient(self, nodal_fields),
        )? * self.volume();
        let scale = self
            .stabilization
            .scalar_scale(self.field_tangent(constitutive_model)?);
        Ok(projected
            + self
                .stabilization
                .offsets(nodal_fields.iter())
                .into_iter()
                .map(|offset| offset * (scale * offset))
                .sum::<Quantity<<C::Balance as Diffusive>::Energy>>()
                * 0.5)
    }
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_fields: &NodalFields<C::Balance>,
    ) -> Result<ElementNodalForces<C::Balance>, VirtualElementError> {
        let flux = constitutive_model.flux(&DiffusiveVirtualElement::<C::Balance>::gradient(
            self,
            nodal_fields,
        ))?;
        let volume = self.volume();
        let scale = self
            .stabilization
            .scalar_scale(self.field_tangent(constitutive_model)?);
        let adjoint = self
            .stabilization
            .adjoint(&self.stabilization.offsets(nodal_fields.iter()));
        Ok(self.gradient_vectors()[0]
            .iter()
            .zip(adjoint)
            .map(|(gradient_vector, adjoint)| {
                -flux.contract_with(gradient_vector) * volume + scale * adjoint
            })
            .collect())
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_fields: &NodalFields<C::Balance>,
    ) -> Result<ElementNodalStiffnesses<C::Balance>, VirtualElementError> {
        let tangent = constitutive_model.tangent(
            &DiffusiveVirtualElement::<C::Balance>::gradient(self, nodal_fields),
        )?;
        let volume = self.volume();
        let scale = self
            .stabilization
            .scalar_scale(self.field_tangent(constitutive_model)?);
        let gradient_vectors = &self.gradient_vectors()[0];
        Ok(gradient_vectors
            .iter()
            .enumerate()
            .map(|(node_a, gradient_vector_a)| {
                gradient_vectors
                    .iter()
                    .enumerate()
                    .map(|(node_b, gradient_vector_b)| {
                        -(&tangent * gradient_vector_b).contract_with(gradient_vector_a) * volume
                            + scale * self.stabilization.gram(node_a, node_b)
                    })
                    .collect()
            })
            .collect())
    }
}

impl Element {
    /// The largest entry of the tangent of the flux at no gradient.
    fn field_tangent<C>(
        &self,
        constitutive_model: &C,
    ) -> Result<Quantity<<C::Balance as Diffusive>::Tangent>, VirtualElementError>
    where
        C: Diffusion,
    {
        Ok(constitutive_model.tangent(&TensorRank1::zero())?.norm_inf())
    }
}
