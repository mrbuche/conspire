mod density;

use crate::{
    cbm::Weighting,
    domain::{
        NodalReferenceCoordinates,
        density::NoDensity,
        nodal::{block::Block, node::Node},
    },
    geometry::mesh::PrimitiveConnectivity,
};

impl<C>
    From<(
        C,
        PrimitiveConnectivity<3, 4>,
        &NodalReferenceCoordinates<3>,
    )> for Block<C>
{
    fn from(
        (constitutive_model, connectivity, reference_coordinates): (
            C,
            PrimitiveConnectivity<3, 4>,
            &NodalReferenceCoordinates<3>,
        ),
    ) -> Self {
        (
            constitutive_model,
            connectivity,
            reference_coordinates,
            Weighting::default(),
        )
            .into()
    }
}

impl<C>
    From<(
        C,
        PrimitiveConnectivity<3, 4>,
        &NodalReferenceCoordinates<3>,
        Weighting,
    )> for Block<C>
{
    fn from(
        (constitutive_model, connectivity, reference_coordinates, weighting): (
            C,
            PrimitiveConnectivity<3, 4>,
            &NodalReferenceCoordinates<3>,
            Weighting,
        ),
    ) -> Self {
        let nodes = Node::vec_from(&connectivity, reference_coordinates, weighting);
        Block::new(constitutive_model, nodes, NoDensity)
    }
}
