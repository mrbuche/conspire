use crate::{
    constitutive::diffusion::{Diffusion, Diffusive},
    domain::{
        diffusion::NodalFields,
        item::diffusion::projection::{forces, stiffnesses},
    },
    math::{Quantity, Tensor, TensorArray, TensorRank1, TensorVector},
    units::{ReciprocalLength, UnitMul},
    vem::element::{
        Element, VirtualElement, VirtualElementError, diffusion::DiffusiveVirtualElement,
    },
};

use crate::domain::item::diffusion::DiffusionItem;

pub type ElementNodalForces<L> = TensorVector<Quantity<L>>;
pub type ElementNodalStiffnesses<L> =
    TensorVector<TensorVector<Quantity<<L as Diffusive>::Stiffness>>>;

pub trait DiffusionVirtualElement<C>
where
    C: Diffusion,
    Self: DiffusiveVirtualElement<C::Balance>
        + DiffusionItem<
            C,
            3,
            Fields = NodalFields<C::Balance>,
            Forces = ElementNodalForces<C::Balance>,
            Stiffnesses = ElementNodalStiffnesses<C::Balance>,
            Error = VirtualElementError,
        >,
{
}

impl<T, C> DiffusionVirtualElement<C> for T
where
    C: Diffusion,
    T: DiffusiveVirtualElement<C::Balance>
        + DiffusionItem<
            C,
            3,
            Fields = NodalFields<C::Balance>,
            Forces = ElementNodalForces<C::Balance>,
            Stiffnesses = ElementNodalStiffnesses<C::Balance>,
            Error = VirtualElementError,
        >,
{
}

impl<C> DiffusionItem<C, 3> for Element
where
    C: Diffusion,
    ReciprocalLength:
        UnitMul<<C::Balance as Diffusive>::Field, Output = <C::Balance as Diffusive>::Gradient>,
{
    type Fields = NodalFields<C::Balance>;
    type Forces = ElementNodalForces<C::Balance>;
    type Stiffnesses = ElementNodalStiffnesses<C::Balance>;
    type Error = VirtualElementError;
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
        let scale = self
            .stabilization
            .scalar_scale(self.field_tangent(constitutive_model)?);
        let adjoint = self
            .stabilization
            .adjoint(&self.stabilization.offsets(nodal_fields.iter()));
        let projected: ElementNodalForces<C::Balance> =
            forces::<_, C::Balance, _, 3>([&flux], [&self.gradient_vectors()[0]], &[self.volume()]);
        Ok(projected
            .into_iter()
            .zip(adjoint)
            .map(|(projected, adjoint)| projected + scale * adjoint)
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
        let scale = self
            .stabilization
            .scalar_scale(self.field_tangent(constitutive_model)?);
        let projected: ElementNodalStiffnesses<C::Balance> = stiffnesses::<_, _, C::Balance, _, 3>(
            [&tangent],
            [&self.gradient_vectors()[0]],
            &[self.volume()],
        );
        Ok(projected
            .into_iter()
            .enumerate()
            .map(|(node_a, row)| {
                row.into_iter()
                    .enumerate()
                    .map(|(node_b, projected)| {
                        projected + scale * self.stabilization.gram(node_a, node_b)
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
