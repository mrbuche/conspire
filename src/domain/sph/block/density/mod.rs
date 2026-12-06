#[cfg(test)]
mod test;

use crate::{
    domain::{
        NodalReferenceCoordinates,
        density::DensityField,
        nodal::block::{Block, solid::density::NodalDensities},
        sph::{Kernel, ParticleError},
    },
    math::{Quantity, Tensor},
    units::{Length, Volume},
};

impl<C, F, const D: usize>
    TryFrom<(
        C,
        F,
        &NodalReferenceCoordinates<D>,
        Vec<Quantity<Volume>>,
        Quantity<Length>,
    )> for Block<C, <F as DensityField<D>>::Resolved<NodalDensities>, D>
where
    F: DensityField<D>,
{
    type Error = ParticleError;
    fn try_from(
        (constitutive_model, density_field, reference_coordinates, volumes, radius): (
            C,
            F,
            &NodalReferenceCoordinates<D>,
            Vec<Quantity<Volume>>,
            Quantity<Length>,
        ),
    ) -> Result<Self, Self::Error> {
        (
            constitutive_model,
            density_field,
            reference_coordinates,
            volumes,
            radius,
            Kernel::default(),
        )
            .try_into()
    }
}

impl<C, F, const D: usize>
    TryFrom<(
        C,
        F,
        &NodalReferenceCoordinates<D>,
        Vec<Quantity<Volume>>,
        Quantity<Length>,
        Kernel,
    )> for Block<C, <F as DensityField<D>>::Resolved<NodalDensities>, D>
where
    F: DensityField<D>,
{
    type Error = ParticleError;
    fn try_from(
        (constitutive_model, density_field, reference_coordinates, volumes, radius, kernel): (
            C,
            F,
            &NodalReferenceCoordinates<D>,
            Vec<Quantity<Volume>>,
            Quantity<Length>,
            Kernel,
        ),
    ) -> Result<Self, Self::Error> {
        let density = density_field.resolve(|field| {
            reference_coordinates
                .iter()
                .map(|coordinate| field.density(coordinate))
                .collect()
        });
        Ok(Block::try_from((
            constitutive_model,
            reference_coordinates,
            volumes,
            radius,
            kernel,
        ))?
        .with_density(density))
    }
}
