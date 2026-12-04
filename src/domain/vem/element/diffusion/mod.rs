pub mod conduction;

pub use conduction::{
    DiffusionElement, DiffusionVirtualElement, ElementNodalForces, ElementNodalStiffnesses,
};

use crate::{
    constitutive::diffusion::Diffusive,
    domain::diffusion::NodalFields,
    math::{Reference, Tensor, TensorRank1},
    units::{ReciprocalLength, UnitMul},
    vem::element::{Element, VirtualElement},
};

pub trait DiffusiveVirtualElement<L>
where
    L: Diffusive,
    Self: VirtualElement,
{
    fn gradient(&self, nodal_fields: &NodalFields<L>) -> TensorRank1<3, Reference, L::Gradient>;
}

impl<L> DiffusiveVirtualElement<L> for Element
where
    L: Diffusive,
    ReciprocalLength: UnitMul<L::Field, Output = L::Gradient>,
{
    fn gradient(&self, nodal_fields: &NodalFields<L>) -> TensorRank1<3, Reference, L::Gradient> {
        nodal_fields
            .iter()
            .zip(&self.gradient_vectors()[0])
            .map(|(nodal_field, gradient_vector)| gradient_vector * nodal_field)
            .sum()
    }
}
