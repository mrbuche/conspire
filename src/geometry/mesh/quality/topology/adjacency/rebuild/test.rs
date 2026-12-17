use super::Tetrahedra;
use crate::geometry::mesh::{Connectivities, Connectivity, Mesh, NodeSets, SideSet, SideSets};

fn mesh() -> Mesh<3> {
    let mut first = Connectivity::Tetrahedral(vec![[0, 1, 2, 3], [0, 2, 1, 4]].into());
    first.label_elements(vec![5, 6]);
    let second = Connectivity::Tetrahedral(vec![[1, 2, 3, 5]].into());
    let mut mesh: Mesh<3> = (
        Connectivities::from((vec![first, second], vec![10, 20])),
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
    mesh.set_side_sets(SideSets::from(vec![
        SideSet::new(vec![(2, 0), (0, 3)]).with_label(7),
    ]));
    mesh.set_node_sets(NodeSets::from(vec![vec![0, 1]]));
    mesh
}

type Block = (Vec<[usize; 4]>, Option<Vec<usize>>);

fn blocks(mesh: &Mesh<3>) -> Vec<Block> {
    mesh.iter()
        .map(|block| match block {
            Connectivity::Tetrahedral(tetrahedra) => (
                tetrahedra.iter().copied().collect(),
                block.element_labels().map(<[usize]>::to_vec),
            ),
            _ => panic!("not tetrahedra"),
        })
        .collect()
}

#[test]
fn the_blocks_their_labels_and_the_sets_are_as_they_were_when_nothing_is_changed() {
    let original = mesh();
    let mut rebuilt = mesh();
    Tetrahedra::from_mesh(&original)
        .unwrap()
        .rebuild(&mut rebuilt);
    assert_eq!(blocks(&rebuilt), blocks(&original));
    assert_eq!(rebuilt.block_labels(), Some(&[10, 20][..]));
    assert_eq!(rebuilt.side_sets(), original.side_sets());
    assert_eq!(rebuilt.node_sets(), original.node_sets());
    assert_eq!(rebuilt.coordinates(), original.coordinates());
}

#[test]
fn the_tetrahedra_put_in_are_in_the_block_of_those_taken_out_with_the_labels_of_those_and_new_ones()
{
    let mut rebuilt = mesh();
    let mut tetrahedra = Tetrahedra::from_mesh(&rebuilt).unwrap();
    tetrahedra
        .replace(&[0, 1], &[[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]])
        .unwrap();
    tetrahedra.rebuild(&mut rebuilt);
    let blocks = blocks(&rebuilt);
    assert_eq!(blocks[0].0.len(), 3);
    let mut labels = blocks[0].1.clone().unwrap();
    labels.sort_unstable();
    assert_eq!(labels, vec![5, 6, 7]);
    assert_eq!(blocks[1], (vec![[1, 2, 3, 5]], None));
    assert_eq!(rebuilt.block_labels(), Some(&[10, 20][..]));
    let sides = rebuilt.side_sets().iter().next().unwrap().sides().to_vec();
    assert_eq!(sides[0], (3, 0));
    assert_eq!(rebuilt.side_sets().iter().next().unwrap().label(), Some(7));
}

#[test]
fn side_sets_naming_elements_that_were_not_there_are_left_as_they_were_and_others_follow() {
    let mut rebuilt = mesh();
    rebuilt.set_side_sets(SideSets::from(vec![SideSet::new(vec![
        (2, 0),
        (3, 2),
        (99, 1),
    ])]));
    let mut tetrahedra = Tetrahedra::from_mesh(&rebuilt).unwrap();
    tetrahedra
        .replace(&[0, 1], &[[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]])
        .unwrap();
    tetrahedra.rebuild(&mut rebuilt);
    let sides = rebuilt.side_sets().iter().next().unwrap().sides().to_vec();
    assert_eq!(sides, vec![(3, 0), (3, 2), (99, 1)]);
}

#[test]
fn a_side_that_names_an_element_that_is_gone_is_not_in_the_side_sets_after() {
    let mut rebuilt = mesh();
    let mut tetrahedra = Tetrahedra::from_mesh(&rebuilt).unwrap();
    tetrahedra.remove(0);
    tetrahedra.rebuild(&mut rebuilt);
    let sides = rebuilt.side_sets().iter().next().unwrap().sides().to_vec();
    assert_eq!(sides, vec![(1, 0)]);
}
