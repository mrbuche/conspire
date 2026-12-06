#[cfg(test)]
mod test;

mod density;

use crate::{
    domain::{
        NodalReferenceCoordinates,
        density::NoDensity,
        nodal::{block::Block, node::Node},
        sph::{Kernel, ParticleError},
    },
    math::Quantity,
    units::{Length, Volume},
};

impl<C, const D: usize>
    TryFrom<(
        C,
        &NodalReferenceCoordinates<D>,
        Vec<Quantity<Volume>>,
        Quantity<Length>,
    )> for Block<C, NoDensity, D>
{
    type Error = ParticleError;
    fn try_from(
        (constitutive_model, reference_coordinates, volumes, radius): (
            C,
            &NodalReferenceCoordinates<D>,
            Vec<Quantity<Volume>>,
            Quantity<Length>,
        ),
    ) -> Result<Self, Self::Error> {
        (
            constitutive_model,
            reference_coordinates,
            volumes,
            radius,
            Kernel::default(),
        )
            .try_into()
    }
}

impl<C, const D: usize>
    TryFrom<(
        C,
        &NodalReferenceCoordinates<D>,
        Vec<Quantity<Volume>>,
        Quantity<Length>,
        Kernel,
    )> for Block<C, NoDensity, D>
{
    type Error = ParticleError;
    fn try_from(
        (constitutive_model, reference_coordinates, volumes, radius, kernel): (
            C,
            &NodalReferenceCoordinates<D>,
            Vec<Quantity<Volume>>,
            Quantity<Length>,
            Kernel,
        ),
    ) -> Result<Self, Self::Error> {
        let nodes =
            Node::vec_from_particles(reference_coordinates.as_slice(), &volumes, radius, kernel)?;
        Ok(Block::new(constitutive_model, nodes, NoDensity))
    }
}
