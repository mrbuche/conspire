#[cfg(test)]
mod test;

use crate::{
    geometry::mesh::{
        Connectivities, Connectivity, Mesh, PrimitiveConnectivity, buffer::prism_tets,
    },
    math::{FxHashMap, FxHashSet, Tensor, TensorVec},
};
use alloc::collections::BTreeMap;
use core::{array::from_fn, cmp::Reverse, iter::once};

/// The labels either side of a sheet, the higher first, or the label of a boundary sheet.
type Pair = (usize, Option<usize>);

/// The middle faces of the sheets between a pair of labels.
type Sheet = (Pair, Vec<Vec<usize>>);

/// A mesh peeled along its sheets.
pub(super) struct PeeledSheets {
    pub(super) mesh: Mesh<3>,
    /// The sheets between each pair of labels.
    pub(super) sheets: Vec<Sheet>,
    /// The nodes free to move: first the middle nodes of the boundary sheets, which are the new
    /// boundary, then every other node that is not on a boundary left as it was.
    pub(super) free: Vec<usize>,
    /// How many of the free nodes, the first of them, are on the new boundary.
    pub(super) boundary: usize,
}

impl Mesh<3> {
    /// Adds the layer of the buffers to a mesh of one block, which is a peel of its whole
    /// boundary into one layer.
    ///
    /// Returns the mesh, without labels, and its nodes with those of the layer first, in the order
    /// they are to be fitted.
    pub(in crate::geometry::mesh) fn peel_boundary(
        self,
    ) -> Result<(Self, Vec<usize>), &'static str> {
        let (connectivities, coordinates) = self.into();
        let labeled: Self = (
            Connectivities::from((connectivities.into_blocks(), vec![0])),
            coordinates,
        )
            .into();
        let PeeledSheets { mesh, free, .. } = labeled.peel(1, &[0])?;
        let (connectivities, coordinates) = mesh.into();
        Ok(((connectivities.into_blocks(), coordinates).into(), free))
    }
    /// Peels the mesh along its sheets, the faces between two blocks, with `layers` layers of
    /// elements on each side.
    ///
    /// Each block gets its own copy of the nodes on the sheets, except the block of the highest
    /// label, which keeps the originals. Each sheet gets one node for each of its own nodes in
    /// between the copies, shared by every sheet that meets at that node. From its copy to that
    /// middle node, each block gets a chain of `layers - 1` more nodes, shared by every sheet of
    /// the block at that node, and each face of a sheet gets `layers` layers of elements in each
    /// of its blocks, between consecutive nodes of the chains, a hexahedron or, for a triangle, a
    /// prism of three tetrahedra, see [`prism_tets`]. The mesh is as it was in shape, as the new
    /// elements have no volume yet and the new nodes are at the old ones, but every element that
    /// touches a sheet has a face on it, and when the middle nodes move to a surface the layers
    /// open around it.
    ///
    /// The faces on the boundary of the mesh of a block with its label among `exposed` are sheets
    /// too, with the block on one side only, so that they get layers in that block alone and their
    /// middle nodes are the new boundary. These sheets are taken in the order of
    /// [`exterior_faces`](Self::exterior_faces), after those between blocks, so that with one
    /// block and one layer the nodes, elements and free nodes are those of
    /// [`buffer_hexes`](Self::buffer_hexes) and [`buffer_tets`](Self::buffer_tets) before their fit.
    ///
    /// The hexahedra must not have an edge pinched, see [`Mesh::resolve_pinches`]. It fails where
    /// `layers` is zero, the blocks are not all hexahedral or all tetrahedral, the labels of the
    /// blocks are missing or not distinct, a face is shared by more than two elements, a sheet
    /// reaches a part of the boundary that is not exposed, or the exposed boundary is not a
    /// manifold.
    pub(super) fn peel(
        &self,
        layers: usize,
        exposed: &[usize],
    ) -> Result<PeeledSheets, &'static str> {
        if layers == 0 {
            return Err("a sheet needs at least one layer on each side");
        }
        match self.iter().next() {
            Some(Connectivity::Hexahedral(_)) => self.peel_sheets::<4, 8>(
                layers,
                exposed,
                |connectivity| matches!(connectivity, Connectivity::Hexahedral(_)),
                |bottom, top| {
                    vec![from_fn(|node| {
                        if node < 4 {
                            bottom[node]
                        } else {
                            top[node - 4]
                        }
                    })]
                },
                Connectivity::Hexahedral,
            ),
            Some(Connectivity::Tetrahedral(_)) => self.peel_sheets::<3, 4>(
                layers,
                exposed,
                |connectivity| matches!(connectivity, Connectivity::Tetrahedral(_)),
                |bottom, top| prism_tets(*bottom, *top).to_vec(),
                Connectivity::Tetrahedral,
            ),
            _ => Err("only hexahedra or tetrahedra can be peeled"),
        }
    }
    fn peel_sheets<const F: usize, const N: usize>(
        &self,
        layers: usize,
        exposed: &[usize],
        of_kind: fn(&Connectivity) -> bool,
        layer: impl Fn(&[usize; F], &[usize; F]) -> Vec<[usize; N]>,
        variant: fn(PrimitiveConnectivity<3, N>) -> Connectivity,
    ) -> Result<PeeledSheets, &'static str> {
        let labels = self.block_labels().ok_or("every block needs a label")?;
        if labels.iter().collect::<FxHashSet<_>>().len() != labels.len() {
            return Err("the blocks need distinct labels");
        }
        let mut owners = FxHashMap::<[usize; F], Vec<(usize, [usize; F])>>::default();
        let mut blocks_of = vec![Vec::<usize>::new(); self.number_of_nodes()];
        let mut blocks = Vec::<Vec<[usize; N]>>::new();
        let alone = labels.len() == 1 && exposed.contains(&labels[0]);
        for (block, connectivity) in self.iter().enumerate() {
            if !of_kind(connectivity) {
                return Err("every block must be of the one kind peeled");
            }
            let mut elements = Vec::new();
            for element in connectivity.iter() {
                elements.push(from_fn(|node| element[node]));
                element.iter().for_each(|&node| {
                    if !blocks_of[node].contains(&block) {
                        blocks_of[node].push(block)
                    }
                });
                for face in connectivity
                    .element_faces(element)
                    .into_iter()
                    .filter(|_| !alone)
                {
                    let face: [usize; F] = from_fn(|node| face[node]);
                    let mut key = face;
                    key.sort_unstable();
                    owners.entry(key).or_default().push((block, face));
                }
            }
            blocks.push(elements);
        }
        blocks_of
            .iter_mut()
            .for_each(|of| of.sort_unstable_by_key(|&block| Reverse(labels[block])));
        let mut exterior = FxHashSet::<usize>::default();
        let mut sheets = Vec::<(usize, Option<usize>, [usize; F])>::new();
        for entries in owners.values() {
            match entries[..] {
                [(a, _)] if exposed.contains(&labels[a]) => {}
                [(_, face)] => exterior.extend(face),
                [(a, first), (b, second)] if a != b => sheets.push(if labels[a] > labels[b] {
                    (a, Some(b), first)
                } else {
                    (b, Some(a), second)
                }),
                [_, _] => {}
                _ => return Err("a face is shared by more than two elements"),
            }
        }
        sheets.sort_unstable();
        let between_blocks = sheets.len();
        if !exposed.is_empty() {
            for face in self.exterior_faces() {
                let face: [usize; F] = from_fn(|node| face[node]);
                let mut key = face;
                key.sort_unstable();
                let block = if alone { 0 } else { owners[&key][0].0 };
                if exposed.contains(&labels[block]) {
                    sheets.push((block, None, face))
                }
            }
        }
        if sheets
            .iter()
            .any(|(_, _, face)| face.iter().any(|node| exterior.contains(node)))
        {
            return Err("a sheet reaches the boundary of the mesh");
        }
        let mut edges = FxHashMap::<[usize; 2], usize>::default();
        for (_, _, face) in &sheets[between_blocks..] {
            for corner in 0..F {
                let [a, b] = [face[corner], face[(corner + 1) % F]];
                *edges.entry([a.min(b), a.max(b)]).or_default() += 1;
            }
        }
        if edges.values().any(|&count| count != 2) {
            return Err("the exposed boundary is not a manifold");
        }
        let pair = |higher: usize, lower: Option<usize>| (labels[higher], lower.map(|b| labels[b]));
        let mut patches_of = vec![Vec::<Pair>::new(); self.number_of_nodes()];
        for &(higher, lower, face) in &sheets {
            for node in face {
                if !patches_of[node].contains(&pair(higher, lower)) {
                    patches_of[node].push(pair(higher, lower))
                }
            }
        }
        let shared = |node: usize, pair: Pair| (node, (patches_of[node].len() < 2).then_some(pair));
        let mut coordinates = self.coordinates().clone();
        let mut duplicate = |node: usize| {
            let point = coordinates[node].clone();
            coordinates.push(point);
            coordinates.len() - 1
        };
        let mut on_sheets: Vec<usize> = sheets
            .iter()
            .flat_map(|(_, _, face)| face.iter().copied())
            .collect();
        on_sheets.sort_unstable();
        on_sheets.dedup();
        let mut copy = FxHashMap::<(usize, usize), usize>::default();
        for &node in &on_sheets {
            for &block in blocks_of[node].iter().skip(1) {
                copy.insert((node, block), duplicate(node));
            }
        }
        let mut middle = FxHashMap::<(usize, Option<Pair>), usize>::default();
        for &(higher, lower, face) in &sheets {
            for node in face {
                middle
                    .entry(shared(node, pair(higher, lower)))
                    .or_insert_with(|| duplicate(node));
            }
        }
        let mut between = FxHashMap::<(usize, usize), Vec<usize>>::default();
        for &(higher, lower, face) in &sheets {
            for node in face {
                for block in once(higher).chain(lower) {
                    between
                        .entry((node, block))
                        .or_insert_with(|| (1..layers).map(|_| duplicate(node)).collect());
                }
            }
        }
        let copy_of = |node: usize, block: usize| copy.get(&(node, block)).copied().unwrap_or(node);
        blocks.iter_mut().enumerate().for_each(|(block, elements)| {
            elements
                .iter_mut()
                .flatten()
                .for_each(|node| *node = copy_of(*node, block))
        });
        let mut middles = BTreeMap::<Pair, Vec<Vec<usize>>>::new();
        for &(higher, lower, face) in &sheets {
            let mid = face.map(|node| middle[&shared(node, pair(higher, lower))]);
            let chain = |block: usize| -> Vec<[usize; F]> {
                once(face.map(|node| copy_of(node, block)))
                    .chain(
                        (0..layers - 1)
                            .map(|level| face.map(|node| between[&(node, block)][level])),
                    )
                    .chain(once(mid))
                    .collect()
            };
            for levels in chain(higher).windows(2) {
                blocks[higher].extend(layer(&levels[0], &levels[1]));
            }
            if let Some(lower) = lower {
                for levels in chain(lower).windows(2).rev() {
                    blocks[lower].extend(layer(&levels[1], &levels[0]));
                }
            }
            middles
                .entry(pair(higher, lower))
                .or_default()
                .push(mid.to_vec());
        }
        let mut listed = FxHashSet::<usize>::default();
        let mut free = Vec::with_capacity(coordinates.len());
        for &(higher, lower, face) in &sheets[between_blocks..] {
            for node in face {
                let node = middle[&shared(node, pair(higher, lower))];
                if listed.insert(node) {
                    free.push(node)
                }
            }
        }
        let boundary = free.len();
        free.extend(
            (0..coordinates.len())
                .filter(|node| !exterior.contains(node) && !listed.contains(node)),
        );
        let connectivities: Vec<Connectivity> = blocks
            .into_iter()
            .map(|elements| variant(elements.into()))
            .collect();
        Ok(PeeledSheets {
            mesh: (
                Connectivities::from((connectivities, labels.to_vec())),
                coordinates,
            )
                .into(),
            sheets: middles.into_iter().collect(),
            free,
            boundary,
        })
    }
}
