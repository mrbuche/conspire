#[cfg(test)]
mod test;

use super::super::{Delaunay, insert::Cavity, quality::circumcenter_of};
use crate::{
    geometry::Coordinate,
    hash::FxHashSet,
    math::{CrossProduct, Quantity, Tensor, TensorVec},
    units::Length,
};
use core::array::from_fn;

/// The size that tetrahedra are to be refined to.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Sizing {
    /// The size at a node is the mean length of the edges of the surface that meet there, and
    /// the size of a point added is interpolated in the tetrahedron that it is in.
    Surface,
    /// The same size everywhere, which is not limited by the size of the surface: a size below
    /// the lengths of its edges gives many points inside, though many tetrahedra can still be
    /// left too large where their centers are refused, and one above them gives few, with
    /// tetrahedra that are as large as the surface allows.
    Uniform(Quantity<Length>),
}

/// What [`Delaunay::refined_mesh`] is to do inside a surface, with settings that are good for a
/// mesh that is to be improved by [`improve_tetrahedra`](crate::geometry::mesh::Mesh::improve_tetrahedra)
/// after.
///
/// A point is added at the center of the sphere through the nodes of a tetrahedron if its radius
/// is over a [ratio](Interior::ratio) of the [size](Interior::size) there, worst first and in
/// rounds, as is done in Delaunay refinement.[^1][^2] It is not added if it is outside the space
/// that the tetrahedron is in, which a face of the surface can be between, or if a node of what
/// it replaces is nearer than the [spacing](Interior::spacing) allows. The surface is never
/// changed.
///
/// The defaults, a ratio of 1.4 and a spacing of 0.7, are not those of the papers, which bound
/// the ratio of the radius to the shortest edge of every tetrahedron, but are what left no
/// tetrahedron too large inside smooth surfaces in tests, with few refusals.
///
/// [^1]: J. R. Ruppert, [J. Algorithms **18**, 548 (1995)](https://doi.org/10.1006/jagm.1995.1021).
/// [^2]: J. R. Shewchuk, [Proc. 14th Ann. Symp. Comput. Geom., 86 (1998)](https://doi.org/10.1145/276884.276894).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interior {
    ratio: f64,
    spacing: f64,
    points: usize,
    rounds: usize,
    size: Sizing,
}

impl Default for Interior {
    fn default() -> Self {
        Self {
            ratio: 1.4,
            spacing: 0.7,
            points: 1_000_000,
            rounds: 40,
            size: Sizing::Surface,
        }
    }
}

impl Interior {
    /// The default settings: a ratio of 1.4, a spacing of 0.7, at most one million points in 40
    /// rounds, and the size of the surface.
    pub fn new() -> Self {
        Self::default()
    }
    /// A point is added in a tetrahedron whose sphere has a radius over this many times the size.
    pub fn ratio(mut self, ratio: f64) -> Self {
        self.ratio = ratio;
        self
    }
    /// A point is not added if a node of what it replaces is nearer than this many times the
    /// size.
    pub fn spacing(mut self, spacing: f64) -> Self {
        self.spacing = spacing;
        self
    }
    /// The most points to add.
    pub fn points(mut self, points: usize) -> Self {
        self.points = points;
        self
    }
    /// The most rounds, in each of which every tetrahedron that is too large is considered once.
    pub fn rounds(mut self, rounds: usize) -> Self {
        self.rounds = rounds;
        self
    }
    /// The size that tetrahedra are to be refined to.
    pub fn size(mut self, size: Sizing) -> Self {
        self.size = size;
        self
    }
    /// The size at each node of a triangulation, whose surface is made up of walls.
    pub(super) fn sizes(
        &self,
        delaunay: &Delaunay<3>,
        walls: &FxHashSet<[usize; 3]>,
    ) -> Vec<Quantity<Length>> {
        match self.size {
            Sizing::Surface => delaunay.nodal_sizes(walls),
            Sizing::Uniform(size) => vec![size; delaunay.points().len()],
        }
    }
    /// Whether the ratio, spacing and a uniform size are positive and finite.
    pub(super) fn is_valid(&self) -> bool {
        let positive = |number: f64| number.is_finite() && number > 0.0;
        positive(self.ratio)
            && positive(self.spacing)
            && match self.size {
                Sizing::Surface => true,
                Sizing::Uniform(size) => positive(size.value()),
            }
    }
}

/// What [`Delaunay::refined_mesh`] did inside the surface.
#[derive(Debug, Default, PartialEq)]
pub struct InteriorReport {
    /// The points added.
    pub added: usize,
    /// The rounds that were made.
    pub rounds: usize,
    /// The tetrahedra refused because a wall is between them and their center, or because the
    /// center is not seen from inside by every face of what it would replace, or because a node
    /// would be left with no tetrahedron.
    pub outside: usize,
    /// The tetrahedra with a center that was too near to a node.
    pub too_near: usize,
    /// The times that a tetrahedron that was refused before was passed over, which it is while it
    /// has the same nodes, though what is around it may have changed.
    pub passed_over: usize,
    /// The tetrahedra that are too large still. There are none unless a limit on points or
    /// rounds was reached, or their centers were refused, as [`outside`](Self::outside) and
    /// [`too_near`](Self::too_near) count. Refusals are many where the surface has long thin
    /// triangles, and also where the size is much smaller than the lengths of its edges.
    pub left: usize,
    /// Whether the limit on points or on rounds was reached with tetrahedra left to refine, and
    /// not whether refusals stopped it.
    pub limited: bool,
}

impl Delaunay<3> {
    /// The size at each node, which is the mean length of the edges of walls that meet at it, and
    /// zero for a node that is not of a wall.
    pub(super) fn nodal_sizes(&self, walls: &FxHashSet<[usize; 3]>) -> Vec<Quantity<Length>> {
        let mut edges: Vec<[usize; 2]> = walls
            .iter()
            .flat_map(|&[a, b, c]| [[a, b], [b, c], [a, c]])
            .collect();
        edges.sort_unstable();
        edges.dedup();
        let mut sums = vec![Quantity::<Length>::default(); self.points.len()];
        let mut counts = vec![0_usize; self.points.len()];
        edges.iter().for_each(|&[a, b]| {
            let length = (&self.points[a] - &self.points[b]).norm();
            [a, b].into_iter().for_each(|node| {
                sums[node] += &length;
                counts[node] += 1;
            })
        });
        sums.into_iter()
            .zip(counts)
            .map(|(sum, count)| sum / count.max(1) as f64)
            .collect()
    }
    /// The size within a tetrahedron, which is the mean of those at its nodes that have one.
    fn size_of(&self, element: usize, sizes: &[Quantity<Length>]) -> Quantity<Length> {
        let known = self
            .nodes(element)
            .iter()
            .map(|&node| sizes[node])
            .filter(|&size| size > Quantity::default())
            .collect::<Vec<_>>();
        known.iter().sum::<Quantity<_>>() / known.len().max(1) as f64
    }
    /// The size at a point, interpolated between the nodes that have one of the tetrahedron that
    /// holds it, which is among those that adding it as the node `node` replaces.
    fn size_at(
        &self,
        cavity: &Cavity,
        node: usize,
        point: &Coordinate<3>,
        sizes: &[Quantity<Length>],
    ) -> Quantity<Length> {
        let holder = cavity
            .simplices
            .iter()
            .copied()
            .find(|&simplex| {
                let nodes = self.nodes(simplex);
                let turn = self.orientation(simplex, 0, nodes[0], &self.points[nodes[0]]);
                (0..4).all(|slot| self.orientation(simplex, slot, node, point) != turn.reverse())
            })
            .expect("the point is not in what it replaces");
        let nodes = self.nodes(holder);
        let volumes: [_; 4] = from_fn(|slot| {
            if sizes[nodes[slot]] > Quantity::default() {
                let mut corners = from_fn(|other| &self.points[nodes[other]]);
                corners[slot] = point;
                let [a, b, c, d] = corners;
                ((b - a).cross(c - a) * (d - a)).abs()
            } else {
                Quantity::default()
            }
        });
        let total = volumes.iter().sum();
        if total > Quantity::default() {
            nodes
                .iter()
                .zip(volumes)
                .map(|(&node, volume)| sizes[node] * volume.ratio(total).value())
                .sum()
        } else {
            self.size_of(holder, sizes)
        }
    }
    /// The tetrahedra inside, with the ratio of the radius of the sphere through their nodes to
    /// the size there, that is above a limit.
    fn too_large(
        &self,
        walls: &FxHashSet<[usize; 3]>,
        sizes: &[Quantity<Length>],
        limit: f64,
    ) -> Vec<(f64, usize)> {
        let inside = self.enclosed(&self.marks(walls));
        (0..self.elements)
            .filter(|&element| inside[element])
            .filter_map(|element| {
                let corners = self.vertices(element);
                let center = circumcenter_of(&corners)?;
                let size = self.size_of(element, sizes);
                if size <= Quantity::default() {
                    return None;
                }
                let ratio = (&center - corners[0]).norm().ratio(size).value();
                (ratio > limit).then_some((ratio, element))
            })
            .collect()
    }
    /// Adds points at the centers of the tetrahedra inside that are too large, worst first, in
    /// rounds, without crossing a wall, and sets the size at each of them to that where it is.
    ///
    /// A tetrahedron that is refused is not tried again while it has the same nodes, and a point is
    /// not added if a node of what it replaces is nearer than the spacing allows. The tetrahedra
    /// are put in order first, and again after.
    pub(super) fn refine_inside(
        &mut self,
        walls: &FxHashSet<[usize; 3]>,
        sizes: &mut Vec<Quantity<Length>>,
        settings: Interior,
    ) -> InteriorReport {
        let mut refined = InteriorReport::default();
        let mut stalled = false;
        let mut refused = FxHashSet::<[usize; 4]>::default();
        let key = |delaunay: &Self, element: usize| {
            let mut nodes: [usize; 4] = from_fn(|slot| delaunay.nodes(element)[slot]);
            nodes.sort_unstable();
            nodes
        };
        while refined.rounds < settings.rounds && refined.added < settings.points {
            self.put_finite_first();
            let mut bad = self.too_large(walls, sizes, settings.ratio);
            bad.retain(|&(_, element)| {
                let skip = refused.contains(&key(self, element));
                refined.passed_over += usize::from(skip);
                !skip
            });
            if bad.is_empty() {
                break;
            }
            bad.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let generations: Vec<(usize, u32)> = bad
                .iter()
                .map(|&(_, element)| (element, self.generation[element]))
                .collect();
            refined.rounds += 1;
            let before = refined.added;
            for (element, generation) in generations {
                if refined.added == settings.points {
                    break;
                }
                if !self.alive(element) || self.generation[element] != generation {
                    continue;
                }
                let center = {
                    let corners = self.vertices(element);
                    match circumcenter_of(&corners) {
                        Some(center) => center,
                        None => continue,
                    }
                };
                let node = self.points.len();
                match self.cavity_within(element, node, &center, walls) {
                    None => {
                        refused.insert(key(self, element));
                        refined.outside += 1;
                    }
                    Some(cavity) => {
                        let size = self.size_at(&cavity, node, &center, sizes);
                        let nearest = cavity
                            .simplices
                            .iter()
                            .flat_map(|&simplex| self.nodes(simplex).iter().copied())
                            .map(|other| (&self.points[other] - &center).norm())
                            .reduce(Quantity::min);
                        if nearest.is_some_and(|nearest| nearest < size * settings.spacing) {
                            refused.insert(key(self, element));
                            refined.too_near += 1;
                        } else {
                            self.points.push(center);
                            sizes.push(size);
                            self.fill(cavity);
                            refined.added += 1;
                        }
                    }
                }
            }
            if refined.added == before {
                stalled = true;
                break;
            }
        }
        self.put_finite_first();
        refined.left = self.too_large(walls, sizes, settings.ratio).len();
        refined.limited = refined.left > 0
            && !stalled
            && (refined.added == settings.points || refined.rounds == settings.rounds);
        refined
    }
}
