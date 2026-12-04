#[cfg(test)]
mod test;

use super::{Sign, Vertex, face::FaceCut};
use crate::math::{FxHashMap, FxHashSet};

pub(super) struct CutCell {
    pub(super) polygons: Vec<Vec<usize>>,
    pub(super) clipped: usize,
}

pub(super) enum Split {
    Unchanged,
    Discarded,
    Cut(CutCell),
}

/// Removes the segments of a cut curve that two faces of a cell both give
/// between the same two vertices.
///
/// Such a segment runs along the edge the two faces share, once in each, so
/// the curve goes out along it and back and takes no area. A polygon of the
/// curve never uses a segment twice, so the pair is no part of one.
pub(super) fn cancel_spikes(adjacency: &mut FxHashMap<Vertex, Vec<Vertex>>) {
    adjacency.values_mut().for_each(|partners| {
        partners.sort_unstable();
        let mut kept = Vec::with_capacity(partners.len());
        let mut at = 0;
        while at < partners.len() {
            if at + 1 < partners.len() && partners[at] == partners[at + 1] {
                at += 2
            } else {
                kept.push(partners[at]);
                at += 1
            }
        }
        *partners = kept;
    });
    adjacency.retain(|_, partners| !partners.is_empty());
}

#[expect(clippy::too_many_arguments)]
pub(super) fn split_cell(
    faces: &[Vec<usize>],
    edges: &[[usize; 2]],
    signs: &FxHashMap<usize, Sign>,
    face_cuts: &FxHashMap<Vec<usize>, FaceCut>,
    face_orientations: &FxHashMap<Vec<usize>, Vec<usize>>,
    face_polygons: &FxHashMap<Vec<usize>, Vec<Vec<usize>>>,
    segments: &FxHashMap<Vec<usize>, Vec<[Vertex; 2]>>,
    crossing_ids: &FxHashMap<[usize; 2], Vec<usize>>,
) -> Result<Split, &'static str> {
    let point = |vertex: Vertex| match vertex {
        Vertex::Node(node) => node,
        Vertex::Crossing(edge, ordinal) => crossing_ids[&edge][ordinal],
    };
    let keyed_faces: Vec<(Vec<usize>, &Vec<usize>)> = faces
        .iter()
        .map(|face| {
            let mut key = face.clone();
            key.sort_unstable();
            (key, face)
        })
        .collect();
    let interior = faces
        .iter()
        .flatten()
        .any(|node| signs[node] == Sign::Inside);
    let mut adjacency = FxHashMap::<Vertex, Vec<Vertex>>::default();
    keyed_faces.iter().for_each(|(key, _)| {
        if let Some(pairs) = segments.get(key) {
            pairs.iter().for_each(|&[one, two]| {
                adjacency.entry(one).or_default().push(two);
                adjacency.entry(two).or_default().push(one);
            })
        }
    });
    edges.iter().for_each(|&[na, nb]| {
        if signs[&na] == Sign::On && signs[&nb] == Sign::On {
            let mut edge = [na, nb];
            edge.sort_unstable();
            let on_sides: Vec<Sign> = keyed_faces
                .iter()
                .filter(|(_, oriented)| oriented.contains(&na) && oriented.contains(&nb))
                .filter_map(|(key, _)| {
                    face_cuts[key]
                        .on_edges
                        .iter()
                        .find_map(|&(key, side)| (key == edge).then_some(side))
                })
                .collect();
            if on_sides.contains(&Sign::Inside) && on_sides.contains(&Sign::Outside) {
                adjacency
                    .entry(Vertex::Node(na))
                    .or_default()
                    .push(Vertex::Node(nb));
                adjacency
                    .entry(Vertex::Node(nb))
                    .or_default()
                    .push(Vertex::Node(na));
            }
        }
    });
    if adjacency.values().any(|partners| partners.len() != 2) {
        cancel_spikes(&mut adjacency);
    }
    if adjacency.is_empty() {
        return Ok(if interior {
            Split::Unchanged
        } else {
            Split::Discarded
        });
    }
    if adjacency.values().any(|partners| partners.len() != 2) {
        // A flush face records no sides along its edges, and the nodes snapped
        // onto it take the surface they were on with them, so the curve left
        // by the crossings around it is not one that closes. Where nothing of
        // the cell is inside, only a sliver of the solid that the snap
        // dropped is left, and the cell is outside. Where something is inside,
        // the cell cannot be cut around a flush face and asks to be refined.
        if keyed_faces.iter().any(|(key, _)| face_cuts[key].flush) {
            return if interior {
                Err("refinement required at a face")
            } else {
                Ok(Split::Discarded)
            };
        }
        return Err("open cut chain within a cell");
    }
    let mut polygons = Vec::<Vec<usize>>::new();
    keyed_faces
        .iter()
        .try_for_each(|(key, oriented)| -> Result<(), &'static str> {
            let cut = &face_cuts[key];
            if cut.flush {
                if interior {
                    return Err("refinement required at a face");
                }
            } else {
                let corners = &face_orientations[key];
                let n = corners.len();
                let at = corners
                    .iter()
                    .position(|&node| node == oriented[0])
                    .unwrap();
                let forward = corners[(at + 1) % n] == oriented[1];
                face_polygons[key].iter().for_each(|polygon| {
                    polygons.push(if forward {
                        polygon.clone()
                    } else {
                        polygon.iter().rev().copied().collect()
                    })
                })
            }
            Ok(())
        })?;
    let clipped = polygons.len();
    let mut keys: Vec<Vertex> = adjacency.keys().copied().collect();
    keys.sort_unstable();
    let mut visited = FxHashSet::<Vertex>::default();
    keys.into_iter().for_each(|start| {
        if visited.insert(start) {
            let mut polygon = vec![point(start)];
            let mut previous = start;
            let mut current = adjacency[&start][0];
            while current != start {
                visited.insert(current);
                polygon.push(point(current));
                let next = if adjacency[&current][0] == previous {
                    adjacency[&current][1]
                } else {
                    adjacency[&current][0]
                };
                previous = current;
                current = next;
            }
            if polygon.len() > 2 {
                polygons.push(polygon);
            }
        }
    });
    if polygons.len() < 4 {
        return Ok(Split::Discarded);
    }
    let nodes: FxHashSet<usize> = polygons.iter().flatten().copied().collect();
    let mut roots = FxHashMap::default();
    fn find(roots: &mut FxHashMap<usize, usize>, node: usize) -> usize {
        let parent = *roots.entry(node).or_insert(node);
        if parent == node {
            node
        } else {
            let root = find(roots, parent);
            roots.insert(node, root);
            root
        }
    }
    polygons.iter().for_each(|polygon| {
        let root = find(&mut roots, polygon[0]);
        polygon[1..].iter().for_each(|&node| {
            let other = find(&mut roots, node);
            roots.insert(other, root);
        })
    });
    let components: FxHashSet<usize> = nodes
        .into_iter()
        .map(|node| find(&mut roots, node))
        .collect();
    if components.len() != 1 {
        return Err("disconnected cell interior requires refinement");
    }
    Ok(Split::Cut(CutCell { polygons, clipped }))
}
