#[cfg(test)]
mod test;

use crate::{
    cbm::Weighting,
    domain::{
        NodalReferenceCoordinates,
        density::DensityField,
        nodal::block::{Block, solid::density::NodalDensities},
    },
    geometry::mesh::PrimitiveConnectivity,
    math::Tensor,
};

impl<C, D>
    From<(
        C,
        D,
        PrimitiveConnectivity<3, 4>,
        &NodalReferenceCoordinates<3>,
        Weighting,
    )> for Block<C, <D as DensityField>::Resolved<NodalDensities>>
where
    D: DensityField,
{
    fn from(
        (constitutive_model, density_field, connectivity, reference_coordinates, weighting): (
            C,
            D,
            PrimitiveConnectivity<3, 4>,
            &NodalReferenceCoordinates<3>,
            Weighting,
        ),
    ) -> Self {
        let density = density_field.resolve(|field| {
            reference_coordinates
                .iter()
                .map(|coordinate| field.density(coordinate))
                .collect()
        });
        Block::from((
            constitutive_model,
            connectivity,
            reference_coordinates,
            weighting,
        ))
        .with_density(density)
    }
}

impl<C, D>
    From<(
        C,
        D,
        PrimitiveConnectivity<3, 4>,
        &NodalReferenceCoordinates<3>,
    )> for Block<C, <D as DensityField>::Resolved<NodalDensities>>
where
    D: DensityField,
{
    fn from(
        (constitutive_model, density_field, connectivity, reference_coordinates): (
            C,
            D,
            PrimitiveConnectivity<3, 4>,
            &NodalReferenceCoordinates<3>,
        ),
    ) -> Self {
        (
            constitutive_model,
            density_field,
            connectivity,
            reference_coordinates,
            Weighting::default(),
        )
            .into()
    }
}
