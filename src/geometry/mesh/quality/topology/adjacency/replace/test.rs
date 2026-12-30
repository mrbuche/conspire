use super::super::{
    Tetrahedra,
    test::{cube, is_consistent},
};
use crate::geometry::mesh::MeshError;

fn sorted(mut tetrahedra: Vec<[usize; 4]>) -> Vec<[usize; 4]> {
    tetrahedra
        .iter_mut()
        .for_each(|nodes| nodes.sort_unstable());
    tetrahedra.sort_unstable();
    tetrahedra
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
fn a_face_that_is_elsewhere_cannot_be_put_in() {
    let mut tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 2, 1, 4], [0, 3, 4, 5]]).unwrap();
    let before = tetrahedra.to_nodes();
    let three = [[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]];
    assert!(tetrahedra.replace(&[0, 1], &three).is_err());
    assert_eq!(tetrahedra.to_nodes(), before);
    assert!(is_consistent(&tetrahedra));
}
