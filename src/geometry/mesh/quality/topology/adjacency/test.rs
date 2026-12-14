use super::{NONE, Tetrahedra, face};
use crate::geometry::mesh::{Connectivity, Mesh, MeshError};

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
