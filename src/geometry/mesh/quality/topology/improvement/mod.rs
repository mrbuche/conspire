#[cfg(test)]
mod test;

use super::invalid::InvalidTetrahedra;
use super::{
    adjacency::Tetrahedra,
    flip::{FLIPS_PER_TETRAHEDRON, FlipReport, SEEDS_BELOW},
    insertion::InsertionReport,
    size::Bounds,
    sliver::SliverReport,
};
use crate::{
    geometry::{
        Coordinates,
        mesh::{Mesh, MeshError},
    },
    hash::FxHashSet,
    math::{Labels, Quantity},
    units::{Angle, Length},
};

/// What to do in [`Mesh::improve_tetrahedra`], with settings that are good for a mesh of tetrahedra made by
/// refining a surface.
///
/// The surface of the mesh is left as it is unless a [`sliver_distance`] is given.
///
/// [`sliver_distance`]: Improvement::sliver_distance
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Improvement {
    insertion_angle: Quantity<Angle>,
    sliver_angle: Quantity<Angle>,
    sliver_distance: Option<Quantity<Length>>,
    size_limit: Option<Quantity<Length>>,
    radius_edge_limit: Option<f64>,
    rounds: usize,
}

impl Default for Improvement {
    fn default() -> Self {
        Self {
            insertion_angle: Angle::degrees(20.0),
            sliver_angle: Angle::degrees(10.0),
            sliver_distance: None,
            size_limit: None,
            radius_edge_limit: None,
            rounds: 1,
        }
    }
}

impl Improvement {
    /// The default settings: nodes are put in under 20 degrees, slivers on the surface are not
    /// taken out, and there is one round.
    pub fn new() -> Self {
        Self::default()
    }
    /// Nodes are put in where a tetrahedron has a smallest dihedral angle under this.
    pub fn insertion_angle(mut self, angle: Quantity<Angle>) -> Self {
        self.insertion_angle = angle;
        self
    }
    /// Flat tetrahedra on the surface are taken out where their smallest dihedral angle is
    /// under this, if there is a [`sliver_distance`](Improvement::sliver_distance).
    pub fn sliver_angle(mut self, angle: Quantity<Angle>) -> Self {
        self.sliver_angle = angle;
        self
    }
    /// Flat tetrahedra on the surface are taken out, which moves the surface by no more than
    /// this distance for each, and in the places of no two that share a node.
    ///
    /// Without it they are left, and the surface is not changed.
    pub fn sliver_distance(mut self, distance: Quantity<Length>) -> Self {
        self.sliver_distance = Some(distance);
        self
    }
    /// No tetrahedron is made with a circumradius larger than this, unless those that it takes
    /// the place of have a larger one.
    ///
    /// Without it, it is the largest that the mesh has, so the mesh is not made coarser.
    pub fn size_limit(mut self, limit: Quantity<Length>) -> Self {
        self.size_limit = Some(limit);
        self
    }
    /// No tetrahedron is made with a circumradius larger than this many times its shortest edge,[^1]
    /// unless those that it takes the place of have a larger one.
    ///
    /// Without it, nothing is done about that, which can leave tetrahedra over the ratio that the
    /// mesh was made to have. Setting it to the ratio that the mesh was made to have keeps that
    /// ratio, and can cost some of the smallest dihedral angle that is gained.
    ///
    /// [^1]: J. R. Shewchuk, [Proc. 14th Symp. Comput. Geom., 86 (1998)](https://doi.org/10.1145/276884.276894).
    pub fn radius_edge_limit(mut self, limit: f64) -> Self {
        self.radius_edge_limit = Some(limit);
        self
    }
    /// The most rounds there are, of everything that is done, which stop earlier if a round
    /// changes nothing.
    ///
    /// A second round makes only a handful of changes, and costs about as much as the first.
    pub fn rounds(mut self, rounds: usize) -> Self {
        self.rounds = rounds;
        self
    }
}

/// What [`Mesh::improve_tetrahedra`] did.
#[derive(Debug, PartialEq)]
pub struct ImprovementReport {
    /// The number of rounds that were made.
    pub rounds: usize,
    /// The number of flips of two tetrahedra into three.
    pub two_to_three: usize,
    /// The number of flips of three tetrahedra into two.
    pub three_to_two: usize,
    /// The number of times an edge with four to seven tetrahedra around it was removed.
    pub edge_removals: usize,
    /// The number of flat tetrahedra on the surface that were taken out.
    pub slivers_removed: usize,
    /// The farthest that the surface was moved by taking out one of them.
    pub surface_moved: Quantity<Length>,
    /// The number of nodes put in.
    pub inserted: usize,
    /// The smallest dihedral angle of the mesh before.
    pub before: Quantity<Angle>,
    /// The smallest dihedral angle of the mesh after.
    pub after: Quantity<Angle>,
    /// The inverted and flat tetrahedra there were before.
    pub invalid_before: InvalidTetrahedra,
    /// Those that could not be taken out.
    pub invalid_after: InvalidTetrahedra,
    /// Whether flips stopped at their limit, with flips left to make.
    pub limited: bool,
}

impl ImprovementReport {
    /// Adds the flips of a pass, and returns how many changes that was.
    fn add_flips(&mut self, flips: &FlipReport) -> usize {
        self.two_to_three += flips.two_to_three;
        self.three_to_two += flips.three_to_two;
        self.edge_removals += flips.edge_removals;
        self.limited |= flips.limited;
        flips.two_to_three + flips.three_to_two + flips.edge_removals
    }
    /// Adds the slivers taken out, and returns how many changes that was.
    fn add_slivers(&mut self, slivers: &SliverReport) -> usize {
        self.slivers_removed += slivers.removed;
        self.surface_moved = Quantity::max(self.surface_moved, slivers.moved);
        slivers.removed
    }
    /// Adds the nodes put in, and returns how many changes that was.
    fn add_inserted(&mut self, inserted: &InsertionReport) -> usize {
        self.inserted += inserted.inserted;
        inserted.inserted
    }
}

impl Mesh<3> {
    /// Raises the smallest dihedral angles of a mesh of tetrahedra, and returns what was done.
    ///
    /// Each round makes these, one after the other, on the same tetrahedra, and the mesh is made
    /// again once at the end.
    ///
    /// 1. [`flip_tetrahedra`](Mesh::flip_tetrahedra).
    /// 2. [`remove_surface_slivers`](Mesh::remove_surface_slivers), if the settings have a
    ///    [distance](Improvement::sliver_distance), under the
    ///    [angle](Improvement::sliver_angle).
    /// 3. [`insert_vertices`](Mesh::insert_vertices), under the
    ///    [angle](Improvement::insertion_angle).
    /// 4. [`flip_tetrahedra`](Mesh::flip_tetrahedra) again.
    ///
    /// Calling those in that order does much the same, but makes the mesh again after each, so
    /// the size limit is found again for each, and equal angles can be broken the other way
    /// because the tetrahedra are renumbered. Each says what it does and what it keeps.
    ///
    /// The mesh must consist of tetrahedra that meet face to face.
    pub fn improve_tetrahedra(
        &mut self,
        settings: Improvement,
    ) -> Result<ImprovementReport, MeshError> {
        let mut tetrahedra = Tetrahedra::from_mesh(self)?;
        let mut points = self.coordinates().clone();
        let mut angles = tetrahedra.angles(&points);
        let before = tetrahedra.smallest(&angles);
        let invalid = tetrahedra.invalid(&points);
        let mut report = ImprovementReport {
            rounds: 0,
            two_to_three: 0,
            three_to_two: 0,
            edge_removals: 0,
            slivers_removed: 0,
            surface_moved: Length::meters(0.0),
            inserted: 0,
            before,
            after: before,
            invalid_before: invalid,
            invalid_after: invalid,
            limited: false,
        };
        let bounds = Bounds {
            size: settings
                .size_limit
                .unwrap_or_else(|| tetrahedra.largest_circumradius(&points)),
            ratio: settings.radius_edge_limit,
        };
        let mut touched = FxHashSet::default();
        for _ in 0..settings.rounds {
            let flips = tetrahedra.flip(
                &points,
                &mut angles,
                FLIPS_PER_TETRAHEDRON,
                SEEDS_BELOW,
                bounds,
            );
            let mut changed = report.add_flips(&flips);
            if let Some(distance) = settings.sliver_distance {
                let slivers = tetrahedra.remove_slivers(
                    &points,
                    &angles,
                    distance,
                    settings.sliver_angle,
                    &mut touched,
                );
                changed += report.add_slivers(&slivers);
            }
            let inserted =
                tetrahedra.insert(&mut points, &mut angles, settings.insertion_angle, bounds);
            changed += report.add_inserted(&inserted);
            let flips = tetrahedra.flip(
                &points,
                &mut angles,
                FLIPS_PER_TETRAHEDRON,
                SEEDS_BELOW,
                bounds,
            );
            changed += report.add_flips(&flips);
            report.rounds += 1;
            if changed == 0 {
                break;
            }
        }
        report.after = tetrahedra.smallest(&angles);
        report.invalid_after = tetrahedra.invalid(&points);
        if report.two_to_three
            + report.three_to_two
            + report.edge_removals
            + report.slivers_removed
            + report.inserted
            > 0
        {
            self.put_in(points, report.inserted);
            tetrahedra.rebuild(self);
        }
        Ok(report)
    }
    /// Takes the coordinates that nodes have been put in, the last `inserted` of which are new,
    /// with node labels after the largest of the others.
    pub(super) fn put_in(&mut self, points: Coordinates<3>, inserted: usize) {
        if let Some(labels) = &self.node_labels {
            let mut labels = labels.as_slice().to_vec();
            let largest = labels.iter().copied().max().unwrap_or(0);
            labels.extend((1..=inserted).map(|new| largest + new));
            let number = labels.len();
            self.node_labels = Some(Labels::new(labels, number));
        }
        self.coordinates = points;
    }
}
