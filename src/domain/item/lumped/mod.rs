use crate::{math::Quantity, mechanics::ReferenceCoordinate, units::Volume};

/// An element that lumps a property per volume at its nodes, from which the lumped masses and
/// heat capacities of a block are derived.
///
/// The property is the density for the mass, and the volumetric heat capacity for the heat
/// capacity, named by `Q`: what the element does with it is the same, and so is what a block
/// derives from it.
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
pub trait LumpedItem<Q> {
    /// The reference coordinates of the nodes of an element, as the element holds them.
    type Coordinates;
    /// What the element is given of the property.
    type Properties;
    /// What the element lumps at its nodes, the lumped value of each in turn.
    type Lumped;
    fn nodal_lumped(
        &self,
        properties: &Self::Properties,
        reference_coordinates: &Self::Coordinates,
    ) -> Self::Lumped;
}

/// An element that shares its volume among its nodes at the points where it samples it.
///
/// The volumes of the samples of a node add up to the volume that the node has of the element.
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
pub trait VolumeItem<const D: usize> {
    /// The reference coordinates of the nodes of an element, as the element holds them.
    type Coordinates;
    /// Calls `sample` with a node of the element, by its place in the element, a reference
    /// position and a volume, for every sample.
    fn for_each_sample(
        &self,
        reference_coordinates: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate<D>, Quantity<Volume>),
    );
}
