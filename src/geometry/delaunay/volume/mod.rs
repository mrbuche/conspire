#[cfg(test)]
pub(super) mod test;

use super::{
    Delaunay,
    found::Found,
    insert::Cavity,
    pending::Pending,
    quality::shortest_edge,
    refine::key,
    surface::{SurfaceCriteria, SurfaceFacet, largest_first},
};
use crate::{
    geometry::{Coordinate, solid::SolidOracle},
    hash::FxHashSet,
    math::{Quantity, Tensor, TensorVec},
    units::Length,
};

/// What [`Delaunay::refine_volume`] asks of the facets on the surface and the tetrahedra inside.
pub struct VolumeCriteria {
    /// The criteria for the facets, whose limits on points and rounds are those of the whole.
    pub surface: SurfaceCriteria,
    /// The ratio of circumradius to shortest edge above which a tetrahedron is refined, which
    /// is known to end only for at least 2, and for surfaces that are smooth.
    pub ratio: f64,
    /// The largest circumradius that a tetrahedron may have.
    pub size: Quantity<Length>,
}

impl VolumeCriteria {
    /// The criteria for the facets, and for the tetrahedra the ratio and the size.
    pub fn new(surface: SurfaceCriteria, ratio: f64, size: Quantity<Length>) -> Self {
        Self {
            surface,
            ratio,
            size,
        }
    }
}

/// What [`Delaunay::refine_volume`] did.
#[derive(Debug, PartialEq)]
pub struct VolumeReport {
    /// The number of points added.
    pub added: usize,
    /// The number of rounds.
    pub rounds: usize,
    /// The number of times that the center of a tetrahedron was not added because it is in the
    /// ball of a surface facet, which is then refined instead.
    pub encroached: usize,
    /// The number of surface facets that do not meet the criteria at the end.
    pub bad_facets: usize,
    /// The number of tetrahedra inside that do not meet the criteria at the end.
    pub bad_cells: usize,
}

impl Delaunay<3> {
    /// Refines the surface as [`refine_surface`](Self::refine_surface) does, and the tetrahedra
    /// inside, which are those whose circumcenters are inside the solid, until all meet the
    /// criteria or a limit is reached.[^1]
    ///
    /// A round refines the facets that are bad, the largest ball first, if there are any. If there
    /// are none, it adds the circumcenter of each tetrahedron that is bad, the largest first,
    /// except that of one that is in the ball of a surface facet. That facet is refined instead,
    /// whether it is bad or not, and the tetrahedron is considered again in the next round.
    /// Nothing is added for a tetrahedron beside one that an insertion before it in the round
    /// replaced. The tetrahedra inside are those that [`carve`](Self::carve) gives.
    ///
    /// [^1]: J. Jamin, P. Alliez, M. Yvinec, and J.-D. Boissonnat, [ACM Trans. Math. Softw.
    ///   **41**, 23 (2015)](https://doi.org/10.1145/2699463).
    pub fn refine_volume(
        &mut self,
        solid: &impl SolidOracle,
        criteria: &VolumeCriteria,
    ) -> VolumeReport {
        let limits = &criteria.surface;
        let mut report = VolumeReport {
            added: 0,
            rounds: 0,
            encroached: 0,
            bad_facets: 0,
            bad_cells: 0,
        };
        let mut found = Found::default();
        let mut pending = Pending::scan(
            self,
            solid,
            &mut found,
            limits,
            Some((criteria.ratio, criteria.size)),
        );
        loop {
            let mut facets = pending.facets();
            let mut cells = pending.cells();
            report.bad_facets = facets.len();
            report.bad_cells = cells.len();
            if (facets.is_empty() && cells.is_empty())
                || report.rounds == limits.rounds
                || report.added == limits.points
            {
                break;
            }
            report.rounds += 1;
            let room = limits.points - report.added;
            let (points, mut destroyed, mut hint) = (self.points.len(), FxHashSet::default(), 0);
            let added = if facets.is_empty() {
                cells.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let (mut added, mut blocking) = (0, Vec::new());
                for (_, nodes, center) in cells {
                    if added == room {
                        break;
                    }
                    if destroyed.contains(&nodes) {
                        continue;
                    }
                    let node = self.points.len();
                    self.points.push(center.clone());
                    match self.cavity(node, hint) {
                        Err(_) => {
                            self.points.swap_remove(node);
                        }
                        Ok(cavity) => {
                            let held = self.encroached(&cavity, &center, solid, &mut found);
                            if held.is_empty() {
                                destroyed.extend(
                                    cavity
                                        .simplices
                                        .iter()
                                        .map(|&simplex| key(self.nodes(simplex))),
                                );
                                hint = self.fill(cavity);
                                added += 1;
                            } else {
                                self.points.swap_remove(node);
                                report.encroached += 1;
                                blocking.extend(held);
                            }
                        }
                    }
                }
                largest_first(&mut blocking);
                blocking.dedup_by_key(|facet| facet.nodes);
                added + self.insert_centers(blocking, room - added, &mut destroyed, &mut hint)
            } else {
                largest_first(&mut facets);
                self.insert_centers(facets, room, &mut destroyed, &mut hint)
            };
            found.forget(&destroyed);
            self.put_finite_first();
            report.added += added;
            if added == 0 {
                break;
            }
            pending.update(self, solid, &mut found, limits, &destroyed, points);
        }
        report
    }
    /// The tetrahedra inside that are bad, each with its circumradius, sorted nodes and
    /// circumcenter.
    #[cfg(test)]
    pub(super) fn bad_cells(
        &self,
        criteria: &VolumeCriteria,
        solid: &impl SolidOracle,
        found: &mut Found,
    ) -> Vec<(f64, [usize; 4], Coordinate<3>)> {
        (0..self.elements)
            .filter_map(|element| {
                self.bad_cell(element, criteria.ratio, criteria.size, solid, found)
            })
            .collect()
    }
    /// The circumradius, sorted nodes and circumcenter of a finite tetrahedron if it is inside and
    /// its circumradius is over the ratio of its shortest edge or over the size.
    pub(super) fn bad_cell(
        &self,
        element: usize,
        ratio: f64,
        size: Quantity<Length>,
        solid: &impl SolidOracle,
        found: &mut Found,
    ) -> Option<(f64, [usize; 4], Coordinate<3>)> {
        let (center, inside) = self.side(element, solid, found)?;
        let radius = (&center - &self.points[self.nodes(element)[0]]).norm();
        let over = radius.ratio(shortest_edge(&self.vertices(element))).value();
        (inside && (over > ratio || radius > size))
            .then(|| (radius.value(), key(self.nodes(element)), center))
    }
    /// The surface facets next to the tetrahedra of a cavity that have the point in their ball,
    /// each once or twice. A ball that has the point in it has it in the ball of the circumsphere
    /// of a tetrahedron beside its facet, so those are the tetrahedra of the cavity.
    fn encroached(
        &self,
        cavity: &Cavity,
        point: &Coordinate<3>,
        solid: &impl SolidOracle,
        found: &mut Found,
    ) -> Vec<SurfaceFacet> {
        cavity
            .simplices
            .iter()
            .flat_map(|&simplex| {
                (0..4).map(move |slot| (simplex, slot, self.neighbors(simplex)[slot]))
            })
            .filter_map(|(simplex, slot, other)| self.facet(simplex, slot, other, solid, found))
            .filter(|facet| (point - &facet.center).norm() < facet.radius)
            .collect()
    }
}
