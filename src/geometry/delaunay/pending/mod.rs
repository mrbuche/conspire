#[cfg(test)]
mod test;

use super::{
    Delaunay,
    found::Found,
    surface::{SurfaceCriteria, SurfaceFacet},
};
use crate::{
    geometry::{Coordinate, delaunay::refine::key, oracle::SolidOracle},
    hash::FxHashMap,
    math::Quantity,
    units::Length,
};
use core::mem::take;

/// A tetrahedron that is bad: its circumradius, and its circumcenter.
type Cell = (f64, Coordinate<3>);

/// The surface facets and the tetrahedra that do not meet the criteria, kept from one round of
/// refinement to the next.
///
/// Whether a facet is bad depends on the two tetrahedra beside it, and whether a tetrahedron is
/// bad on it alone, so an insertion only changes them for the tetrahedra that it replaces and
/// adds. After the first scan of all of them, the set is updated from the tetrahedra that an
/// insertion has made, which are those with one of its nodes, rather than from all of them.
pub(super) struct Pending {
    /// The facets that are bad, by the slots of the two tetrahedra beside each.
    facets: FxHashMap<[usize; 2], SurfaceFacet>,
    /// The tetrahedra that are bad, by slot, with the generation of the slot.
    cells: FxHashMap<usize, (u32, Cell)>,
    /// The ratio and size above which a tetrahedron is bad, if they are kept.
    limits: Option<(f64, Quantity<Length>)>,
}

/// A tetrahedron that is bad, with its circumradius, sorted nodes and circumcenter, and its slot
/// with the generation of the slot.
pub(super) type Candidate = (f64, [usize; 4], Coordinate<3>, (usize, u32));

impl Pending {
    /// What is bad in the triangulation, found from all of it, for the facets by the criteria and
    /// for the tetrahedra by the ratio and the size, if there are any.
    pub(super) fn scan(
        delaunay: &Delaunay<3>,
        solid: &impl SolidOracle,
        found: &mut Found,
        surface: &SurfaceCriteria,
        cells: Option<(f64, Quantity<Length>)>,
    ) -> Self {
        if found.curvature != surface.is_relative() {
            found.balls.clear();
            found.curvature = surface.is_relative();
        }
        let mut pending = Self {
            facets: FxHashMap::default(),
            cells: FxHashMap::default(),
            limits: cells,
        };
        delaunay
            .facets(solid, found)
            .into_iter()
            .filter(|facet| delaunay.is_bad(facet, surface))
            .for_each(|facet| pending.add(facet));
        if let Some((ratio, size)) = cells {
            (0..delaunay.len())
                .filter(|&element| delaunay.is_finite(element))
                .for_each(|element| pending.cell(delaunay, element, ratio, size, solid, found));
        }
        pending
    }
    /// Updates what is bad after points are inserted, from the tetrahedra that were made.
    pub(super) fn update(
        &mut self,
        delaunay: &mut Delaunay<3>,
        solid: &impl SolidOracle,
        found: &mut Found,
        surface: &SurfaceCriteria,
    ) {
        self.facets
            .retain(|_, facet| delaunay.current(&facet.slots));
        self.cells
            .retain(|&slot, &mut (generation, _)| delaunay.current(&[(slot, generation)]));
        let mut created = take(&mut delaunay.created);
        created.sort_unstable();
        created.dedup();
        created
            .into_iter()
            .filter(|&element| delaunay.is_finite(element))
            .for_each(|element| {
                if let Some((ratio, size)) = self.limits {
                    self.cell(delaunay, element, ratio, size, solid, found);
                }
                (0..4).for_each(|slot| {
                    let other = delaunay.neighbors(element)[slot];
                    if let Some(facet) = delaunay.facet(element, slot, other, solid, found)
                        && delaunay.is_bad(&facet, surface)
                    {
                        self.add(facet)
                    }
                })
            });
    }
    fn cell(
        &mut self,
        delaunay: &Delaunay<3>,
        element: usize,
        ratio: f64,
        size: Quantity<Length>,
        solid: &impl SolidOracle,
        found: &mut Found,
    ) {
        if let Some((radius, _, center)) = delaunay.bad_cell(element, ratio, size, solid, found) {
            self.cells
                .insert(element, (delaunay.generation[element], (radius, center)));
        }
    }
    fn add(&mut self, facet: SurfaceFacet) {
        let mut pair = [facet.slots[0].0, facet.slots[1].0];
        pair.sort_unstable();
        self.facets.insert(pair, facet);
    }
    /// The bad facets.
    pub(super) fn facets(&self, delaunay: &Delaunay<3>) -> Vec<SurfaceFacet> {
        self.facets
            .values()
            .filter(|facet| delaunay.current(&facet.slots))
            .cloned()
            .collect()
    }
    /// The bad tetrahedra.
    pub(super) fn cells(&self, delaunay: &Delaunay<3>) -> Vec<Candidate> {
        self.cells
            .iter()
            .filter(|&(&slot, &(generation, _))| delaunay.current(&[(slot, generation)]))
            .map(|(&slot, &(generation, (radius, ref center)))| {
                (
                    radius,
                    key(delaunay.nodes(slot)),
                    center.clone(),
                    (slot, generation),
                )
            })
            .collect()
    }
}
