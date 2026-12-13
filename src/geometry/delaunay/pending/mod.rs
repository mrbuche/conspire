#[cfg(test)]
mod test;

use super::{
    Delaunay,
    found::Found,
    surface::{SurfaceCriteria, SurfaceFacet},
};
use crate::{
    geometry::{Coordinate, solid::SolidOracle},
    hash::{FxHashMap, FxHashSet},
    math::Quantity,
    units::Length,
};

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
    /// The facets that are bad, by the sorted nodes of the two tetrahedra beside each.
    facets: FxHashMap<[[usize; 4]; 2], SurfaceFacet>,
    /// The tetrahedra that are bad, by their sorted nodes.
    cells: FxHashMap<[usize; 4], Cell>,
    /// The ratio and size above which a tetrahedron is bad, if they are kept.
    limits: Option<(f64, Quantity<Length>)>,
}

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
            (0..delaunay.elements)
                .filter_map(|element| delaunay.bad_cell(element, ratio, size, solid, found))
                .for_each(|(radius, nodes, center)| {
                    pending.cells.insert(nodes, (radius, center));
                });
        }
        pending
    }
    /// Updates what is bad after points are inserted, given the tetrahedra that were replaced and
    /// the number of points before, so that the tetrahedra with a node from that number on are
    /// new.
    ///
    /// The triangulation must have its finite tetrahedra first, as after
    /// [`put_finite_first`](Delaunay::put_finite_first).
    pub(super) fn update(
        &mut self,
        delaunay: &Delaunay<3>,
        solid: &impl SolidOracle,
        found: &mut Found,
        surface: &SurfaceCriteria,
        replaced: &FxHashSet<[usize; 4]>,
        points: usize,
    ) {
        self.facets
            .retain(|pair, _| !pair.iter().any(|nodes| replaced.contains(nodes)));
        self.cells.retain(|nodes, _| !replaced.contains(nodes));
        (0..delaunay.elements)
            .filter(|&element| delaunay.nodes(element).iter().any(|&node| node >= points))
            .for_each(|element| {
                if let Some((ratio, size)) = self.limits
                    && let Some((radius, nodes, center)) =
                        delaunay.bad_cell(element, ratio, size, solid, found)
                {
                    self.cells.insert(nodes, (radius, center));
                }
                (0..4).for_each(|slot| {
                    let other = delaunay.neighbors(element)[slot];
                    if other < delaunay.elements
                        && let Some(facet) = delaunay.facet(element, slot, other, solid, found)
                        && delaunay.is_bad(&facet, surface)
                    {
                        self.add(facet)
                    }
                })
            });
    }
    fn add(&mut self, facet: SurfaceFacet) {
        let mut pair = facet.tetrahedra;
        pair.sort_unstable();
        self.facets.insert(pair, facet);
    }
    /// The bad facets.
    pub(super) fn facets(&self) -> Vec<SurfaceFacet> {
        self.facets.values().cloned().collect()
    }
    /// The bad tetrahedra, each with its circumradius, sorted nodes and circumcenter.
    pub(super) fn cells(&self) -> Vec<(f64, [usize; 4], Coordinate<3>)> {
        self.cells
            .iter()
            .map(|(&nodes, (radius, center))| (*radius, nodes, center.clone()))
            .collect()
    }
}
