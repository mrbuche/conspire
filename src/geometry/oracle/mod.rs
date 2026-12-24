mod solid;
mod surface;

pub(crate) use self::solid::{halved_crossing, nearest_surviving};
pub use self::{
    solid::{Partition, SolidOracle},
    surface::SurfaceOracle,
};

use crate::geometry::{Coordinate, Direction};

/// A closest point of a surface, with the unit normal there, which is outward for a solid.
pub struct Projection {
    /// A point on the surface.
    pub point: Coordinate<3>,
    /// The unit normal of the surface at the point.
    pub normal: Direction<3>,
    /// Whether the point is provably the closest point of the surface, not only one on it.
    pub exact: bool,
}
