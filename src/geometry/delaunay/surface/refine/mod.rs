#[cfg(test)]
mod test;

use super::{
    super::{Delaunay, found::Found, pending::Pending},
    SurfaceCriteria, SurfaceFacet, SurfaceReport,
};
use crate::{
    geometry::oracle::SolidOracle,
    math::{Tensor, TensorVec},
};

/// Puts the facet with the largest ball first.
pub(in super::super) fn largest_first(facets: &mut [SurfaceFacet]) {
    facets.sort_by(|a, b| {
        b.radius
            .value()
            .total_cmp(&a.radius.value())
            .then_with(|| a.nodes.cmp(&b.nodes))
    });
}

impl Delaunay<3> {
    /// Adds the center of the ball of each surface facet that does not meet the criteria, the one
    /// with the largest ball first, in rounds, until every facet does or a limit is reached.
    ///
    /// Each point is on the surface, and the surface is found again in each round, as the
    /// triangles that it passes through. A facet is left to the next round if an insertion
    /// before it in the round replaced a tetrahedron beside it. Points can be added outside the
    /// convex hull, which grows to hold them. Nothing is added for a facet whose ball center is
    /// at a node already. The facets that meet the criteria at the end are exactly those that
    /// [`surface_facets`](Self::surface_facets) returns, so it can be found again.
    pub fn refine_surface(
        &mut self,
        solid: &impl SolidOracle,
        criteria: &SurfaceCriteria,
    ) -> SurfaceReport {
        let mut report = SurfaceReport {
            added: 0,
            rounds: 0,
            bad: 0,
        };
        let mut found = Found::default();
        let mut pending = Pending::scan(self, solid, &mut found, criteria, None);
        loop {
            let mut bad = pending.facets(self);
            report.bad = bad.len();
            if bad.is_empty() || report.rounds == criteria.rounds || report.added == criteria.points
            {
                break;
            }
            report.rounds += 1;
            largest_first(&mut bad);
            let room = criteria.points - report.added;
            let added = self.insert_centers(bad, room, &mut 0);
            report.added += added;
            if added == 0 {
                break;
            }
            pending.update(self, solid, &mut found, criteria);
        }
        self.put_finite_first();
        report
    }
    /// Adds the center of the ball of each facet, in order, up to a number of them, except for
    /// a facet beside a tetrahedron that an insertion replaced. It returns the number added, and
    /// leaves in `hint` where the last was.
    pub(in super::super) fn insert_centers(
        &mut self,
        facets: Vec<SurfaceFacet>,
        room: usize,
        hint: &mut usize,
    ) -> usize {
        let mut added = 0;
        for facet in facets {
            if added == room {
                break;
            }
            if !self.current(&facet.slots) {
                continue;
            }
            *hint = facet.slots[0].0;
            let node = self.points.len();
            self.points.push(facet.center);
            match self.cavity(node, *hint) {
                Ok(cavity) => {
                    *hint = self.fill(cavity);
                    added += 1;
                }
                Err(_) => {
                    self.points.swap_remove(node);
                }
            }
        }
        added
    }
}
