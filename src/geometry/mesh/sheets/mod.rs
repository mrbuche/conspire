#[cfg(test)]
mod test;

mod conform;
mod peel;
mod tetrahedra;

use crate::{
    geometry::mesh::{Connectivities, Connectivity, Mesh},
    math::FxHashMap,
};
use alloc::collections::BTreeMap;
use core::array::from_fn;

const EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

impl Mesh<3> {
    /// Relabels hexahedra until no edge is pinched, and gives the number of relabelings.
    ///
    /// An edge is pinched where four hexahedra surround it and each differs in label from the two
    /// beside it, so that the surfaces between the blocks cross along the edge and no sheet
    /// between two blocks can be kept apart from the others there. Where an edge is pinched the
    /// hexahedron around it with the lowest label, or the lowest index among those, takes the
    /// higher label of the two beside it, so the later block wins as where solids overlap. That is
    /// not the label that best keeps the volumes of the blocks, only a repeatable one, and as each
    /// relabeling raises a label it cannot undo another forever.
    ///
    /// An edge on the boundary with three hexahedra around it is pinched too, as the outside is a
    /// fourth, where both of the two on the ends differ in label from the one between them. There
    /// the end of the lower label than the middle takes that of the middle, or where neither is
    /// lower the middle takes the higher label of the ends.
    ///
    /// The nodes, the other hexahedra and the order of the blocks by label are kept, but the
    /// node, side and element sets are dropped when any hexahedron is relabeled. It fails where a
    /// block is not hexahedral or has no label.
    ///
    /// Tetrahedra have no four around an edge, so for them an edge is pinched where four or more
    /// runs of labels surround it, and a node where a label has more than one island among the
    /// tetrahedra around it, the tetrahedra of an island sharing faces. Around a pinched edge the
    /// run of the lowest label takes the highest label beside it, as for hexahedra, and around a
    /// pinched node the smallest island of a repeated label takes the label it shares the most
    /// faces with, and the relabeling goes on until nothing is pinched. A mesh of tetrahedra
    /// fails where a block is not tetrahedral or has no label, or the pinches are not resolved.
    pub fn resolve_pinches(&mut self) -> Result<usize, &'static str> {
        if matches!(self.iter().next(), Some(Connectivity::Tetrahedral(_))) {
            return self.resolve_tetrahedral_pinches();
        }
        let labels = self.block_labels().ok_or("every block needs a label")?;
        let mut hexahedra = Vec::<[usize; 8]>::new();
        let mut owners = Vec::<usize>::new();
        for (block, &label) in self.iter().zip(labels) {
            let Connectivity::Hexahedral(elements) = block else {
                return Err("pinches are only resolved between hexahedra");
            };
            for element in elements.iter() {
                hexahedra.push(from_fn(|node| element[node]));
                owners.push(label);
            }
        }
        let rings = rings(&hexahedra);
        let corners = corners(&hexahedra);
        let mut relabeled = 0;
        loop {
            let before = relabeled;
            for &ring in &rings {
                let labels = ring.map(|hexahedron| owners[hexahedron]);
                if (0..4).all(|at| labels[at] != labels[(at + 1) % 4]) {
                    let lowest = (1..4).fold(0, |lowest, at| {
                        if (labels[at], ring[at]) < (labels[lowest], ring[lowest]) {
                            at
                        } else {
                            lowest
                        }
                    });
                    owners[ring[lowest]] = labels[(lowest + 1) % 4].max(labels[(lowest + 3) % 4]);
                    relabeled += 1;
                }
            }
            for &[first, middle, last] in &corners {
                let between = owners[middle];
                if owners[first] != between && owners[last] != between {
                    match [first, last]
                        .into_iter()
                        .filter(|&end| owners[end] < between)
                        .min_by_key(|&end| (owners[end], end))
                    {
                        Some(end) => owners[end] = between,
                        None => owners[middle] = owners[first].max(owners[last]),
                    }
                    relabeled += 1;
                }
            }
            if relabeled == before {
                break;
            }
        }
        if relabeled > 0 {
            let mut grouped = BTreeMap::<usize, Vec<[usize; 8]>>::new();
            hexahedra
                .into_iter()
                .zip(owners)
                .for_each(|(hexahedron, label)| grouped.entry(label).or_default().push(hexahedron));
            let (blocks, labels): (Vec<Connectivity>, Vec<usize>) = grouped
                .into_iter()
                .map(|(label, elements)| (Connectivity::Hexahedral(elements.into()), label))
                .unzip();
            *self = (
                Connectivities::from((blocks, labels)),
                self.coordinates().clone(),
            )
                .into();
        }
        Ok(relabeled)
    }
}

fn around_edges(hexahedra: &[[usize; 8]]) -> impl Iterator<Item = Vec<usize>> {
    let mut around = FxHashMap::<[usize; 2], Vec<usize>>::default();
    for (index, hexahedron) in hexahedra.iter().enumerate() {
        for edge in EDGES {
            let [a, b] = edge.map(|node| hexahedron[node]);
            around.entry([a.min(b), a.max(b)]).or_default().push(index);
        }
    }
    around.into_values()
}

fn beside(hexahedra: &[[usize; 8]], a: usize, b: usize) -> bool {
    hexahedra[a]
        .iter()
        .filter(|node| hexahedra[b].contains(node))
        .count()
        >= 4
}

fn corners(hexahedra: &[[usize; 8]]) -> Vec<[usize; 3]> {
    let mut corners: Vec<[usize; 3]> = around_edges(hexahedra)
        .filter(|around| around.len() == 3)
        .filter_map(|around| {
            let &middle = around.iter().find(|&&middle| {
                around
                    .iter()
                    .all(|&other| other == middle || beside(hexahedra, middle, other))
            })?;
            let mut ends = around.into_iter().filter(|&other| other != middle);
            let [first, last] = [ends.next()?, ends.next()?];
            (!beside(hexahedra, first, last)).then_some([first.min(last), middle, first.max(last)])
        })
        .collect();
    corners.sort_unstable();
    corners
}

fn rings(hexahedra: &[[usize; 8]]) -> Vec<[usize; 4]> {
    let mut rings: Vec<[usize; 4]> =
        around_edges(hexahedra)
            .filter(|around| around.len() == 4)
            .filter_map(|around| {
                let first = around[0];
                let neighbors: Vec<usize> = around[1..]
                    .iter()
                    .copied()
                    .filter(|&other| beside(hexahedra, first, other))
                    .collect();
                let [second, last] = neighbors.try_into().ok()?;
                let opposite = *around
                    .iter()
                    .find(|&&other| ![first, second, last].contains(&other))?;
                (beside(hexahedra, second, opposite) && beside(hexahedra, opposite, last))
                    .then_some([first, second.min(last), opposite, second.max(last)])
            })
            .collect();
    rings.sort_unstable();
    rings
}
