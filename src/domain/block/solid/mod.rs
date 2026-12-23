#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub(crate) mod plastic;
#[cfg_attr(not(any(feature = "fem", feature = "vem")), allow(dead_code))]
pub mod viscoplastic;

#[cfg(any(
    feature = "cbm",
    feature = "fem",
    feature = "qmm",
    feature = "sph",
    feature = "vem"
))]
use crate::domain::{NodalCoordinates, NodalVelocities, block::Items, item::solid::SolidItem};

/// What a block says about the solid elements it holds, from which its solid assembly is derived.
///
/// An item is an element, or whatever else is a [`SolidItem`] of a set of nodes. The laws are
/// written once for every [`SolidItems`], not once for each method of discretization: a block
/// names its constitutive model and its items, and how the coordinates of an item are gathered
/// from the coordinates of the nodes.
#[cfg(any(
    feature = "cbm",
    feature = "fem",
    feature = "qmm",
    feature = "sph",
    feature = "vem"
))]
pub trait SolidItems<const D: usize>
where
    Self: Items,
{
    /// The constitutive model of the block.
    type Model;
    /// The element that is an item of the block.
    type Item: SolidItem;
    /// The constitutive model of the block.
    fn model(&self) -> &Self::Model;
    /// An item of the block.
    fn item(&self, item: usize) -> &Self::Item;
    /// Calls the function with the coordinates of an item.
    fn with_coordinates<T>(
        &self,
        item: usize,
        nodal_coordinates: &NodalCoordinates<D>,
        function: impl FnOnce(&<Self::Item as SolidItem>::Coordinates) -> T,
    ) -> T;
    /// Calls the function with the coordinates and velocities of an item.
    fn with_coordinates_and_velocities<T>(
        &self,
        item: usize,
        nodal_coordinates: &NodalCoordinates<D>,
        nodal_velocities: &NodalVelocities<D>,
        function: impl FnOnce(
            &<Self::Item as SolidItem>::Coordinates,
            &<Self::Item as SolidItem>::Velocities,
        ) -> T,
    ) -> T;
}
