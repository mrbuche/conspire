use super::{
    super::{super::Predicates, Delaunay, Facet},
    Splits,
};
use crate::{
    geometry::Coordinate,
    hash::FxHashMap,
    math::{CrossProduct, Tensor},
};
use core::{cmp::Ordering, iter::once};

/// The directed edges of a triangle.
pub(super) fn sides([a, b, c]: [usize; 3]) -> [[usize; 2]; 3] {
    [[a, b], [b, c], [c, a]]
}

/// Triangles that are found by their directed edges.
#[derive(Default)]
struct Triangles {
    /// The nodes of each triangle.
    nodes: Vec<[usize; 3]>,
    /// The triangle that each directed edge is of.
    owners: FxHashMap<[usize; 2], usize>,
}

impl Triangles {
    /// Puts a triangle in a place, or after the last one.
    fn set(&mut self, index: usize, triangle: [usize; 3]) {
        if index == self.nodes.len() {
            self.nodes.push(triangle)
        } else {
            sides(self.nodes[index]).iter().for_each(|side| {
                if self.owners.get(side) == Some(&index) {
                    self.owners.remove(side);
                }
            });
            self.nodes[index] = triangle
        }
        sides(triangle).into_iter().for_each(|side| {
            self.owners.insert(side, index);
        })
    }
    /// The node of a triangle that is not an end of one of its edges.
    fn apex(&self, index: usize, [u, v]: [usize; 2]) -> usize {
        self.nodes[index]
            .into_iter()
            .find(|&node| node != u && node != v)
            .expect("a triangle has three nodes")
    }
    /// Splits the triangle with a directed edge at points along it, returning where the parts are.
    fn split(&mut self, [u, v]: [usize; 2], points: impl Iterator<Item = usize>) -> Vec<usize> {
        let mut index = self.owners[&[u, v]];
        let apex = self.apex(index, [u, v]);
        let mut from = u;
        points
            .chain([v])
            .map(|to| {
                let at = index;
                self.set(at, [from, to, apex]);
                from = to;
                index = self.nodes.len();
                at
            })
            .collect()
    }
    /// Splits a triangle in three at a point inside it, returning where the parts are.
    fn divide(&mut self, index: usize, node: usize) -> Vec<usize> {
        let [a, b, c] = self.nodes[index];
        let next = self.nodes.len();
        self.set(index, [a, b, node]);
        self.set(next, [b, c, node]);
        self.set(next + 1, [c, a, node]);
        vec![index, next, next + 1]
    }
}

/// The constrained Delaunay triangulation of a facet, kept so that points can be added to it.
///
/// Each triangle turns as those of the surface do. No node of a neighbor of one is inside its
/// circle, which is where the plane of the facet cuts the sphere through the triangle and a node
/// off the plane, so that the tests are those of the tetrahedra, exact and with the same ties
/// broken the same way. That makes the triangulation of given points the only one.
pub(super) struct FacetMesh {
    /// The triangles of the facet as they are now.
    triangles: Triangles,
    /// A node off the plane of the facet.
    off: usize,
    /// How the triangles turn with that node.
    turn: Ordering,
    /// The edges of the triangles that have no triangle across them.
    outline: Vec<[usize; 2]>,
    /// The last triangle made.
    last: usize,
}

impl FacetMesh {
    /// The triangulation of a facet with the points that split segments and those placed in it.
    ///
    /// It starts from the triangles of the surface, splits those with a segment that has points
    /// on it, flips edges, and then adds the points placed in the facet one at a time.
    pub(super) fn new(delaunay: &Delaunay<3>, facet: &Facet, splits: &Splits) -> Self {
        let mut triangles = Triangles::default();
        facet
            .triangles
            .iter()
            .enumerate()
            .for_each(|(index, &triangle)| triangles.set(index, triangle));
        let outline: Vec<[usize; 2]> = facet
            .triangles
            .iter()
            .flat_map(|&triangle| sides(triangle))
            .filter(|&[u, v]| !triangles.owners.contains_key(&[v, u]))
            .collect();
        outline.into_iter().for_each(|[u, v]| {
            if let Some(points) = splits.get(&[u.min(v), u.max(v)]) {
                if u < v {
                    triangles.split([u, v], points.iter().copied());
                } else {
                    triangles.split([u, v], points.iter().rev().copied());
                }
            }
        });
        let first = facet.triangles[0];
        let (off, turn) = (0..delaunay.points().len())
            .map(|node| {
                let turn = delaunay.orient_nodes(|slot| {
                    let node = if slot == 3 { node } else { first[slot] };
                    (node, &delaunay.points()[node])
                });
                (node, turn)
            })
            .find(|&(_, turn)| turn != Ordering::Equal)
            .expect("the points are not in one plane");
        let edges: Vec<[usize; 2]> = triangles
            .nodes
            .iter()
            .flat_map(|&triangle| sides(triangle))
            .collect();
        let outline = edges
            .iter()
            .copied()
            .filter(|&[u, v]| !triangles.owners.contains_key(&[v, u]))
            .collect();
        let mut mesh = Self {
            triangles,
            off,
            turn,
            outline,
            last: 0,
        };
        mesh.flip(delaunay, edges);
        facet
            .triangles
            .iter()
            .flat_map(|&triangle| splits.within(triangle))
            .for_each(|&node| {
                let made = mesh.add(delaunay, node, mesh.last);
                mesh.flip_around(delaunay, &made)
            });
        mesh
    }
    /// The nodes of the triangles.
    pub(super) fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles.nodes
    }
    /// The edges of the triangles that have no triangle across them, in no order.
    pub(super) fn outline(&self) -> impl Iterator<Item = [usize; 2]> {
        self.outline.iter().copied()
    }
    /// The edge of the outline that is between a triangle and a point of the plane of the facet,
    /// found by going from the triangle towards the point, or none if the facet holds the point.
    pub(super) fn blocking(
        &self,
        delaunay: &Delaunay<3>,
        triangle: [usize; 3],
        point: &Coordinate<3>,
    ) -> Option<[usize; 2]> {
        let points = delaunay.points();
        let mut index = self.index(triangle)?;
        for _ in 0..self.triangles.nodes.len() {
            let [u, v] = sides(self.triangles.nodes[index])
                .into_iter()
                .find(|&[u, v]| {
                    let apex = self.triangles.apex(index, [u, v]);
                    let edge = &points[v] - &points[u];
                    let inward = edge.cross(&points[apex] - &points[u]);
                    let toward = edge.cross(point - &points[u]);
                    (inward * toward).value() < 0.0
                })?;
            let Some(&next) = self.triangles.owners.get(&[v, u]) else {
                return Some([u, v]);
            };
            index = next
        }
        None
    }
    /// Where a directed edge of a triangle is among those of all of them.
    pub(super) fn place(&self, edge: [usize; 2]) -> (usize, usize) {
        let index = self.triangles.owners[&edge];
        let side = sides(self.triangles.nodes[index])
            .iter()
            .position(|&side| side == edge);
        (index, side.expect("a triangle has its edges"))
    }
    /// The index of a triangle of the facet.
    fn index(&self, triangle: [usize; 3]) -> Option<usize> {
        let owner = self.triangles.owners.get(&[triangle[0], triangle[1]]);
        owner
            .copied()
            .filter(|&index| self.triangles.nodes[index] == triangle)
    }
    /// Whether a triangle is still one of the facet.
    pub(super) fn has(&self, triangle: [usize; 3]) -> bool {
        self.index(triangle).is_some()
    }
    /// The nodes of the triangles, without the rest.
    pub(super) fn into_triangles(self) -> Vec<[usize; 3]> {
        self.triangles.nodes
    }
    /// Adds a point placed in the facet, looking for it from a triangle near it.
    pub(super) fn insert(&mut self, delaunay: &Delaunay<3>, node: usize, near: [usize; 3]) {
        let from = self.index(near).unwrap_or(self.last);
        let made = self.add(delaunay, node, from);
        self.flip_around(delaunay, &made)
    }
    /// Adds a point that splits an edge of the outline, which is nothing where the facet does not
    /// have the edge.
    pub(super) fn split_edge(&mut self, delaunay: &Delaunay<3>, [a, b]: [usize; 2], node: usize) {
        let edge = [[a, b], [b, a]]
            .into_iter()
            .find(|edge| self.triangles.owners.contains_key(edge));
        if let Some(edge) = edge {
            let made = self.split_side(edge, node);
            self.flip_around(delaunay, &made)
        }
    }
    /// Splits the triangle with a directed edge at a point on it, returning where the parts are.
    fn split_side(&mut self, [u, v]: [usize; 2], node: usize) -> Vec<usize> {
        if let Some(edge) = self.outline.iter().position(|&edge| edge == [u, v]) {
            self.outline[edge] = [u, node];
            self.outline.push([node, v])
        }
        self.triangles.split([u, v], once(node))
    }
    /// The sides of a triangle, each with the side of it that a point is on.
    ///
    /// The point is on the inner side of an edge where it turns with the node off the plane as
    /// the triangle does.
    fn sided(
        &self,
        delaunay: &Delaunay<3>,
        index: usize,
        node: usize,
    ) -> [([usize; 2], Ordering); 3] {
        let point = |node: usize| (node, &delaunay.points()[node]);
        sides(self.triangles.nodes[index]).map(|[u, v]| {
            let side = delaunay.orient_nodes(|slot| point([u, v, node, self.off][slot]));
            ([u, v], side)
        })
    }
    /// The triangle that holds a point, found by going from one triangle to the next across a
    /// side that the point is beyond, and then by trying them all if that leaves the facet or goes
    /// on for longer than there are triangles.
    fn holding(&self, delaunay: &Delaunay<3>, node: usize, from: usize) -> Option<usize> {
        let mut index = from;
        for _ in 0..self.triangles.nodes.len() {
            let sided = self.sided(delaunay, index, node);
            if sided.iter().all(|&(_, side)| side != self.turn.reverse()) {
                return Some(index);
            }
            let across = sided
                .into_iter()
                .filter(|&(_, side)| side == self.turn.reverse())
                .find_map(|([u, v], _)| self.triangles.owners.get(&[v, u]));
            let Some(&next) = across else { break };
            index = next
        }
        (0..self.triangles.nodes.len()).find(|&index| {
            self.sided(delaunay, index, node)
                .iter()
                .all(|&(_, side)| side != self.turn.reverse())
        })
    }
    /// Splits the triangle that holds a point in three, or, where the point is on an edge, the
    /// triangles with that edge in two each, returning where the parts are.
    ///
    /// Of two triangles with a point on their edge, the one earlier among them is split first.
    fn add(&mut self, delaunay: &Delaunay<3>, node: usize, from: usize) -> Vec<usize> {
        let index = self
            .holding(delaunay, node, from)
            .expect("a point of a facet is in one of its triangles");
        let on = self
            .sided(delaunay, index, node)
            .into_iter()
            .find(|&(_, side)| side == Ordering::Equal);
        let made = match on {
            Some(([u, v], _)) => {
                let other = self.triangles.owners.get(&[v, u]).copied();
                let [first, second] = match other {
                    Some(other) if other < index => [[v, u], [u, v]],
                    _ => [[u, v], [v, u]],
                };
                let mut made = self.split_side(first, node);
                if other.is_some() {
                    made.extend(self.split_side(second, node))
                }
                made
            }
            None => self.triangles.divide(index, node),
        };
        self.last = made[made.len() - 1];
        made
    }
    /// Flips from the edges of some triangles.
    fn flip_around(&mut self, delaunay: &Delaunay<3>, triangles: &[usize]) {
        let edges = triangles
            .iter()
            .flat_map(|&index| sides(self.triangles.nodes[index]))
            .collect();
        self.flip(delaunay, edges)
    }
    /// Flips edges between two triangles until none has a node of one inside the circle of the
    /// other, starting from the edges given.
    fn flip(&mut self, delaunay: &Delaunay<3>, mut edges: Vec<[usize; 2]>) {
        let point = |node: usize| (node, &delaunay.points()[node]);
        let triangles = &mut self.triangles;
        while let Some([u, v]) = edges.pop() {
            let (Some(&here), Some(&there)) =
                (triangles.owners.get(&[u, v]), triangles.owners.get(&[v, u]))
            else {
                continue;
            };
            let w = triangles.apex(here, [u, v]);
            let z = triangles.apex(there, [u, v]);
            if delaunay.ball_nodes(|slot| point([u, v, w, self.off, z][slot])) == self.turn {
                triangles.set(here, [u, z, w]);
                triangles.set(there, [z, v, w]);
                edges.extend([[u, z], [z, v], [v, w], [w, u]]);
            }
        }
    }
}
