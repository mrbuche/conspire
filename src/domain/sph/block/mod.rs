#[cfg(test)]
mod test;

mod density;

use crate::{
    domain::{
        NodalReferenceCoordinates,
        density::NoDensity,
        nodal::{block::Block, node::Node},
        sph::{Kernel, ParticleError, Particles},
    },
    math::Quantity,
    units::Length,
};

impl<C, P, const D: usize> TryFrom<(C, &NodalReferenceCoordinates<D>, P, Quantity<Length>)>
    for Block<C, NoDensity, D>
where
    P: Particles<D>,
{
    type Error = ParticleError;
    fn try_from(
        (constitutive_model, reference_coordinates, particles, radius): (
            C,
            &NodalReferenceCoordinates<D>,
            P,
            Quantity<Length>,
        ),
    ) -> Result<Self, Self::Error> {
        (
            constitutive_model,
            reference_coordinates,
            particles,
            radius,
            Kernel::default(),
        )
            .try_into()
    }
}

impl<C, P, const D: usize>
    TryFrom<(
        C,
        &NodalReferenceCoordinates<D>,
        P,
        Quantity<Length>,
        Kernel,
    )> for Block<C, NoDensity, D>
where
    P: Particles<D>,
{
    type Error = ParticleError;
    fn try_from(
        (constitutive_model, reference_coordinates, particles, radius, kernel): (
            C,
            &NodalReferenceCoordinates<D>,
            P,
            Quantity<Length>,
            Kernel,
        ),
    ) -> Result<Self, Self::Error> {
        let nodes =
            Node::vec_from_particles(reference_coordinates.as_slice(), &particles, radius, kernel)?;
        Ok(Block::new(constitutive_model, nodes, NoDensity))
    }
}
