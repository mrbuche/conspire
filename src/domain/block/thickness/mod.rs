use super::Items;
use crate::{math::Quantity, units::Length};

/// A block of items that are extruded by a thickness, each of which has its own.
///
/// The sides of such an item have an area that is the length of the side times the thickness.
pub trait ThicknessItems
where
    Self: Items,
{
    /// The thickness of an item.
    fn thickness_of(&self, item: usize) -> Quantity<Length>;
}
