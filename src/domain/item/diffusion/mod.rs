#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod projection;

use crate::{
    constitutive::diffusion::{Diffusion, Diffusive},
    math::Quantity,
};

/// An element of a block of a diffusive law, of a set of nodes, from which the potential and the
/// nodal forces and stiffnesses of the block are derived.
///
/// The fields of an element are those of its nodes, gathered as the element holds them.
#[cfg_attr(
    not(any(
        feature = "cbm",
        feature = "fem",
        feature = "qmm",
        feature = "sph",
        feature = "vem"
    )),
    allow(dead_code)
)]
pub trait DiffusionItem<C, const D: usize>
where
    C: Diffusion<D>,
{
    type Fields;
    type Forces;
    type Stiffnesses;
    type Error;
    fn potential(
        &self,
        constitutive_model: &C,
        nodal_fields: &Self::Fields,
    ) -> Result<Quantity<<C::Balance as Diffusive>::Energy>, Self::Error>;
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_fields: &Self::Fields,
    ) -> Result<Self::Forces, Self::Error>;
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_fields: &Self::Fields,
    ) -> Result<Self::Stiffnesses, Self::Error>;
}
