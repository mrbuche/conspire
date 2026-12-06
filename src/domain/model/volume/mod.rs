use crate::{
    domain::{
        Blocks, ElementModel, Model, NodalReferenceCoordinates,
        block::{Elements, lumped::VolumeItems},
        item::lumped::VolumeItem,
    },
    math::{Quantity, QuantityVector, Tensor},
    mechanics::ReferenceCoordinate,
    units::Volume,
};

/// The volume that each node has of the elements around it.
pub type NodalVolumes = QuantityVector<Volume>;

/// Elements that share their volume among their nodes at the points where they sample it.
pub trait NodalVolumeElements<const D: usize>
where
    Self: Elements,
{
    /// Calls `sample` with a node, a reference position and a volume for every sample, where the
    /// volumes of the samples of a node add up to the volume of the node.
    fn for_each_sample(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate<D>, Quantity<Volume>),
    );
    fn nodal_volumes_into(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        nodal_volumes: &mut NodalVolumes,
    ) {
        self.for_each_sample(reference_coordinates, &mut |node, _, volume| {
            nodal_volumes[node] += volume
        })
    }
}

impl<B, const D: usize> NodalVolumeElements<D> for B
where
    B: VolumeItems<D>,
{
    fn for_each_sample(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate<D>, Quantity<Volume>),
    ) {
        (0..self.number_of_items()).for_each(|item| {
            let nodes = self.lumped_nodes_of(item);
            self.with_reference_coordinates(item, reference_coordinates, |coordinates| {
                self.item(item)
                    .for_each_sample(coordinates, &mut |local, position, volume| {
                        sample(nodes.as_ref()[local], position, volume)
                    })
            })
        })
    }
}

impl<B1, B2, const D: usize> NodalVolumeElements<D> for Blocks<B1, B2>
where
    B1: NodalVolumeElements<D>,
    B2: NodalVolumeElements<D>,
{
    fn for_each_sample(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate<D>, Quantity<Volume>),
    ) {
        self.0.for_each_sample(reference_coordinates, &mut *sample);
        self.1.for_each_sample(reference_coordinates, &mut *sample)
    }
}

impl<B, const D: usize> NodalVolumeElements<D> for Model<B, D>
where
    B: NodalVolumeElements<D>,
{
    fn for_each_sample(
        &self,
        reference_coordinates: &NodalReferenceCoordinates<D>,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate<D>, Quantity<Volume>),
    ) {
        self.blocks.for_each_sample(reference_coordinates, sample)
    }
}

impl<B, const D: usize> Model<B, D>
where
    B: NodalVolumeElements<D>,
{
    /// The volume that each node has of the elements around it, whose sum is the volume.
    pub fn nodal_volumes(&self) -> NodalVolumes {
        let mut nodal_volumes = NodalVolumes::zero(self.coordinates().len());
        self.nodal_volumes_into(self.coordinates(), &mut nodal_volumes);
        nodal_volumes
    }
}

impl NodalVolumes {
    /// The volume of the elements, which is the sum over their nodes.
    pub fn volume(&self) -> Quantity<Volume> {
        self.iter().copied().sum()
    }
}
