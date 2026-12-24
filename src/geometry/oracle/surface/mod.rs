use super::Projection;
use crate::{geometry::Coordinate, math::Quantity, units::Length};

/// A surface that points can be projected onto.
pub trait SurfaceOracle {
    /// A point of the surface near the point, the nearest if it can be told, and the normal there.
    fn project(&self, point: &Coordinate<3>) -> Option<Projection>;
    /// As [`project`](Self::project), where points of the surface within the tolerance of being as
    /// near as each other are all nearest, so that one is given for them together.
    ///
    /// A surface with only ever one nearest point, as this takes it to be, has no ties.
    fn project_tied(
        &self,
        point: &Coordinate<3>,
        _tolerance: Quantity<Length>,
    ) -> Option<Projection> {
        self.project(point)
    }
}

impl<S: SurfaceOracle + ?Sized> SurfaceOracle for &S {
    fn project(&self, point: &Coordinate<3>) -> Option<Projection> {
        (**self).project(point)
    }
    fn project_tied(
        &self,
        point: &Coordinate<3>,
        tolerance: Quantity<Length>,
    ) -> Option<Projection> {
        (**self).project_tied(point, tolerance)
    }
}
