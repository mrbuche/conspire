use super::{NONE, Tetrahedra, face};
use crate::geometry::mesh::{Connectivity, Mesh, MeshError, SideSet, SideSets};

fn cube() -> Vec<[usize; 4]> {
    vec![
        [0, 1, 3, 7],
        [0, 3, 2, 7],
        [0, 2, 6, 7],
        [0, 6, 4, 7],
        [0, 4, 5, 7],
        [0, 5, 1, 7],
    ]
}

fn is_consistent(tetrahedra: &Tetrahedra) -> bool {
    tetrahedra.slots().all(|slot| {
        (0..4).all(|opposite| match tetrahedra.neighbor(slot, opposite) {
            None => tetrahedra.neighbors[slot][opposite] == NONE,
            Some(other) => {
                tetrahedra.is_alive(other)
                    && (0..4).any(|back| {
                        tetrahedra.neighbor(other, back) == Some(slot)
                            && face(&tetrahedra.nodes(other), back)
                                == face(&tetrahedra.nodes(slot), opposite)
                    })
            }
        })
    })
}

fn sorted(mut tetrahedra: Vec<[usize; 4]>) -> Vec<[usize; 4]> {
    tetrahedra
        .iter_mut()
        .for_each(|nodes| nodes.sort_unstable());
    tetrahedra.sort_unstable();
    tetrahedra
}

#[test]
fn the_tetrahedra_of_a_cube_know_their_neighbors() {
    let tetrahedra = Tetrahedra::new(cube()).unwrap();
    assert_eq!(tetrahedra.len(), 6);
    assert!(is_consistent(&tetrahedra));
    let boundary = tetrahedra
        .slots()
        .map(|slot| {
            (0..4)
                .filter(|&opposite| tetrahedra.neighbor(slot, opposite).is_none())
                .count()
        })
        .sum::<usize>();
    assert_eq!(boundary, 12);
    assert_eq!(tetrahedra.neighbor(0, 1), Some(1));
    assert_eq!(tetrahedra.neighbor(0, 2), Some(5));
    assert_eq!(tetrahedra.neighbor(0, 0), None);
    assert_eq!(tetrahedra.neighbor(0, 3), None);
}

#[test]
fn three_tetrahedra_on_one_face_are_not_conforming() {
    let result = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]]);
    assert!(matches!(result, Err(MeshError::Nonconforming)));
}

#[test]
fn a_mesh_that_is_not_all_tetrahedra_has_none() {
    let mesh = Mesh::from((
        vec![Connectivity::Hexahedral(
            vec![[0, 1, 2, 3, 4, 5, 6, 7]].into(),
        )],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
        .into(),
    ));
    assert!(matches!(
        Tetrahedra::from_mesh(&mesh),
        Err(MeshError::TetrahedraRequired)
    ));
}

#[test]
fn the_tetrahedra_of_a_mesh_are_those_of_its_blocks() {
    let mesh = Mesh::from((
        vec![
            Connectivity::Tetrahedral(vec![[0, 1, 2, 3]].into()),
            Connectivity::Tetrahedral(vec![[1, 2, 3, 4]].into()),
        ],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
        .into(),
    ));
    let tetrahedra = Tetrahedra::from_mesh(&mesh).unwrap();
    assert_eq!(tetrahedra.to_nodes(), vec![[0, 1, 2, 3], [1, 2, 3, 4]]);
    assert_eq!(tetrahedra.neighbor(0, 0), Some(1));
    assert_eq!(tetrahedra.neighbor(1, 3), Some(0));
}

#[test]
fn two_tetrahedra_become_three_and_back_with_every_neighbor_kept() {
    let mut tetrahedra =
        Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 4], [1, 2, 3, 5], [0, 2, 4, 6]]).unwrap();
    let before = sorted(tetrahedra.to_nodes());
    let three = tetrahedra
        .replace(&[0, 1], &[[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]])
        .unwrap();
    assert_eq!(three.len(), 3);
    assert_eq!(tetrahedra.len(), 5);
    assert!(is_consistent(&tetrahedra));
    assert!(!tetrahedra.is_alive(0) || three.contains(&0));
    let back = tetrahedra
        .replace(&three, &[[0, 1, 2, 3], [0, 1, 2, 4]])
        .unwrap();
    assert_eq!(back.len(), 2);
    assert_eq!(tetrahedra.len(), 4);
    assert!(is_consistent(&tetrahedra));
    assert_eq!(sorted(tetrahedra.to_nodes()), before);
}

#[test]
fn a_freed_slot_is_used_again_before_a_new_one_is_made() {
    let mut tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 4]]).unwrap();
    let three = tetrahedra
        .replace(&[0, 1], &[[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]])
        .unwrap();
    assert_eq!(tetrahedra.nodes.len(), 3);
    assert_eq!(three.iter().filter(|&&slot| slot < 2).count(), 2);
    tetrahedra
        .replace(&three, &[[0, 1, 2, 3], [0, 1, 2, 4]])
        .unwrap();
    assert_eq!(tetrahedra.nodes.len(), 3);
}

#[test]
fn what_does_not_fill_the_hole_is_refused_and_nothing_changes() {
    let mut tetrahedra = Tetrahedra::new(cube()).unwrap();
    let nodes = tetrahedra.nodes.clone();
    let neighbors = tetrahedra.neighbors.clone();
    assert!(matches!(
        tetrahedra.replace(&[0, 1], &[[0, 1, 3, 7]]),
        Err(MeshError::Nonconforming)
    ));
    assert!(matches!(
        tetrahedra.replace(&[9], &[[0, 1, 3, 7]]),
        Err(MeshError::Nonconforming)
    ));
    assert_eq!(tetrahedra.nodes, nodes);
    assert_eq!(tetrahedra.neighbors, neighbors);
    assert!(tetrahedra.free.is_empty());
}

#[test]
fn what_closes_on_itself_does_not_fill_the_hole() {
    let mut tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 4]]).unwrap();
    assert!(matches!(
        tetrahedra.replace(&[0, 1], &[[0, 1, 2, 5], [0, 1, 2, 5]]),
        Err(MeshError::Nonconforming)
    ));
    assert_eq!(tetrahedra.len(), 2);
}

#[test]
fn a_tetrahedron_that_is_gone_cannot_be_taken_out_again() {
    let mut tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 4]]).unwrap();
    let three = tetrahedra
        .replace(&[0, 1], &[[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]])
        .unwrap();
    tetrahedra
        .replace(&three, &[[0, 1, 2, 3], [0, 1, 2, 4]])
        .unwrap();
    let gone = (0..tetrahedra.nodes.len())
        .find(|&slot| !tetrahedra.is_alive(slot))
        .unwrap();
    assert!(matches!(
        tetrahedra.replace(&[gone], &[[0, 1, 2, 3]]),
        Err(MeshError::Nonconforming)
    ));
    assert_eq!(tetrahedra.len(), 2);
}

#[test]
fn the_tetrahedra_around_an_edge_are_each_across_a_face_from_the_next() {
    let tetrahedra = Tetrahedra::new(vec![[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]]).unwrap();
    let ring = tetrahedra.ring(0, [3, 4], 3).unwrap();
    assert_eq!(ring.len(), 3);
    assert_eq!(ring[0], 0);
    (0..3).for_each(|index| {
        let (this, next) = (ring[index], ring[(index + 1) % 3]);
        assert!((0..4).any(|opposite| tetrahedra.neighbor(this, opposite) == Some(next)));
    });
    let mut around = ring.clone();
    around.sort_unstable();
    assert_eq!(around, vec![0, 1, 2]);
    assert_eq!(tetrahedra.ring(2, [4, 3], 3).unwrap()[0], 2);
}

#[test]
fn a_ring_that_is_too_long_or_runs_out_at_the_boundary_is_none() {
    let tetrahedra = Tetrahedra::new(vec![[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]]).unwrap();
    assert!(tetrahedra.ring(0, [3, 4], 2).is_none());
    assert!(tetrahedra.ring(0, [3, 4], 3).is_some());
    let pair = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 2, 1, 4]]).unwrap();
    assert!(pair.ring(0, [0, 1], 8).is_none());
    assert!(pair.ring(0, [3, 4], 8).is_none());
}

#[test]
fn the_tetrahedra_of_a_mesh_are_in_their_blocks_with_their_labels_and_those_that_a_side_set_names_frozen()
 {
    let mut first = Connectivity::Tetrahedral(vec![[0, 1, 2, 3], [0, 2, 1, 4]].into());
    first.label_elements(vec![5, 6]);
    let second = Connectivity::Tetrahedral(vec![[1, 2, 3, 5]].into());
    let mut mesh: Mesh<3> = (
        vec![first, second],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 1.0],
        ]
        .into(),
    )
        .into();
    mesh.set_side_sets(SideSets::from(vec![SideSet::new(vec![(1, 0)])]));
    let tetrahedra = Tetrahedra::from_mesh(&mesh).unwrap();
    assert_eq!(tetrahedra.len(), 3);
    assert_eq!(
        (0..3)
            .map(|slot| tetrahedra.block(slot))
            .collect::<Vec<_>>(),
        vec![0, 0, 1]
    );
    assert_eq!(tetrahedra.labels[..2], [5, 6]);
    assert_eq!(tetrahedra.labeled, vec![true, false]);
    assert_eq!(tetrahedra.next_label, 7);
    assert_eq!(
        (0..3)
            .map(|slot| tetrahedra.is_frozen(slot))
            .collect::<Vec<_>>(),
        vec![false, true, false]
    );
}

#[test]
fn the_tetrahedra_put_in_are_in_the_block_of_those_taken_out_and_are_not_frozen() {
    let mut tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 4]]).unwrap();
    tetrahedra.labeled = vec![false; 5];
    tetrahedra.blocks[0] = 4;
    tetrahedra.blocks[1] = 4;
    tetrahedra.frozen[0] = true;
    let made = tetrahedra
        .replace(&[0, 1], &[[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]])
        .unwrap();
    assert!(made.iter().all(|&slot| tetrahedra.block(slot) == 4));
    assert!(made.iter().all(|&slot| !tetrahedra.is_frozen(slot)));
    assert!(tetrahedra.replace(&[], &[]).is_err());
}

#[test]
fn the_tetrahedra_put_in_have_the_labels_of_those_taken_out_in_order_and_then_new_ones() {
    let mut tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 4]]).unwrap();
    tetrahedra.labeled = vec![true];
    tetrahedra.labels = vec![7, 3];
    tetrahedra.next_label = 8;
    let made = tetrahedra
        .replace(&[0, 1], &[[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]])
        .unwrap();
    let labels: Vec<usize> = made.iter().map(|&slot| tetrahedra.labels[slot]).collect();
    assert_eq!(labels, vec![7, 3, 8]);
    assert_eq!(tetrahedra.next_label, 9);
    let few = tetrahedra
        .replace(&made, &[[0, 1, 2, 3], [0, 2, 1, 4]])
        .unwrap();
    let labels: Vec<usize> = few.iter().map(|&slot| tetrahedra.labels[slot]).collect();
    assert_eq!(labels, vec![7, 3]);
    assert_eq!(tetrahedra.next_label, 9);
}

#[test]
fn a_block_that_has_no_labels_is_given_none_by_what_is_put_in_it() {
    let mut tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 4]]).unwrap();
    tetrahedra
        .replace(&[0, 1], &[[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]])
        .unwrap();
    assert_eq!(tetrahedra.next_label, 0);
}

#[test]
fn a_tetrahedron_taken_out_leaves_the_faces_that_it_shared_on_the_boundary() {
    let mut tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 4]]).unwrap();
    tetrahedra.remove(0);
    assert_eq!(tetrahedra.len(), 1);
    assert!(!tetrahedra.is_alive(0));
    assert!((0..4).all(|opposite| tetrahedra.neighbor(1, opposite).is_none()));
    let made = tetrahedra.replace(&[1], &[[0, 1, 2, 4]]).unwrap();
    assert_eq!(tetrahedra.len(), 1);
    assert_eq!(made.len(), 1);
}

#[test]
fn a_face_that_is_elsewhere_cannot_be_put_in() {
    let mut tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 2, 1, 4], [0, 3, 4, 5]]).unwrap();
    let before = tetrahedra.to_nodes();
    let three = [[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]];
    assert!(tetrahedra.replace(&[0, 1], &three).is_err());
    assert_eq!(tetrahedra.to_nodes(), before);
    assert!(is_consistent(&tetrahedra));
}
