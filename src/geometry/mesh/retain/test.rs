use crate::geometry::{
    Coordinates,
    mesh::{
        Connectivities, Connectivity, Mesh, NodeSet, NodeSets, SideSet, SideSets,
        test::{COORDINATES, mesh},
    },
};
use core::array::from_fn;

#[test]
fn retains_elements_and_compacts_nodes() {
    let mut mesh = mesh();
    let mut seen = Vec::new();
    mesh.retain_elements(|index, _, _| {
        seen.push(index);
        index < 2
    });
    assert_eq!(seen, (0..12).collect::<Vec<_>>());
    match &mesh.connectivities()[0] {
        Connectivity::Triangular(triangles) => {
            assert_eq!(
                triangles.iter().copied().collect::<Vec<_>>(),
                [[0, 1, 2], [0, 3, 1]]
            )
        }
        _ => panic!("expected Triangular block"),
    }
    assert_eq!(mesh.number_of_nodes(), 4);
    assert_eq!(
        mesh.coordinates(),
        &Coordinates::from([
            COORDINATES[0].clone(),
            COORDINATES[2].clone(),
            COORDINATES[1].clone(),
            COORDINATES[3].clone(),
        ])
    )
}

#[test]
fn retaining_nothing_leaves_no_nodes() {
    let mut mesh = mesh();
    mesh.retain_elements(|_, _, _| false);
    assert_eq!(mesh.number_of_nodes(), 0);
    match &mesh.connectivities()[0] {
        Connectivity::Triangular(triangles) => assert!(triangles.iter().next().is_none()),
        _ => panic!("expected Triangular block"),
    }
}

fn with_unused_nodes() -> Mesh<3> {
    let mut first = Connectivity::Tetrahedral(vec![[1, 2, 4, 5]].into());
    first.label_elements(vec![100]);
    let mut second = Connectivity::Tetrahedral(vec![[2, 4, 5, 6]].into());
    second.label_elements(vec![200]);
    let coordinates = Coordinates::from(
        (0..8)
            .map(|node| [node as f64, (node * node) as f64, 1.0 / (1.0 + node as f64)])
            .collect::<Vec<_>>(),
    );
    let mut mesh = Mesh::from((
        Connectivities::from((vec![first, second], vec![10, 20])),
        coordinates,
        (0..8).map(|node| 10 + node).collect(),
    ));
    mesh.set_node_sets(NodeSets::from(vec![
        NodeSet::new(vec![0, 1, 3, 4]).with_label(1),
        NodeSet::new(vec![0, 3, 7]).with_label(2),
        NodeSet::new(vec![5, 6]).with_label(3),
    ]));
    mesh.set_side_sets(SideSets::from(vec![
        SideSet::new(vec![(1, 0)]).with_label(9),
    ]));
    mesh
}

fn nodes_of_elements(mesh: &Mesh<3>) -> Vec<Vec<[f64; 3]>> {
    mesh.iter()
        .flat_map(|block| block.iter())
        .map(|element| {
            element
                .iter()
                .map(|&node| from_fn(|axis| mesh.coordinates()[node][axis].value()))
                .collect()
        })
        .collect()
}

#[test]
fn nodes_that_no_element_has_are_taken_out_and_the_others_keep_their_order() {
    let mut mesh = with_unused_nodes();
    let before = nodes_of_elements(&mesh);
    assert_eq!(mesh.remove_unused_nodes(), 3);
    assert_eq!(mesh.number_of_nodes(), 5);
    assert_eq!(nodes_of_elements(&mesh), before);
    let elements: Vec<Vec<usize>> = mesh
        .iter()
        .flat_map(|block| block.iter().map(<[usize]>::to_vec))
        .collect();
    assert_eq!(elements, vec![vec![0, 1, 2, 3], vec![1, 2, 3, 4]]);
    assert_eq!(mesh.remove_unused_nodes(), 0);
}

#[test]
fn nothing_is_changed_if_every_node_is_of_an_element() {
    let mut mesh = mesh();
    let before = mesh.coordinates().clone();
    assert_eq!(mesh.remove_unused_nodes(), 0);
    assert_eq!(mesh.coordinates(), &before);
}

#[test]
fn the_labels_and_the_sets_of_a_mesh_follow_the_nodes_that_are_left() {
    let mut mesh = with_unused_nodes();
    let faces = mesh.side_sets().iter().next().unwrap().faces().to_vec();
    mesh.remove_unused_nodes();
    assert_eq!(mesh.block_labels(), Some(&[10, 20][..]));
    let element_labels: Vec<Option<Vec<usize>>> = mesh
        .iter()
        .map(|block| block.element_labels().map(<[usize]>::to_vec))
        .collect();
    assert_eq!(element_labels, vec![Some(vec![100]), Some(vec![200])]);
    assert_eq!(mesh.node_labels(), Some(&[11, 12, 14, 15, 16][..]));
    let sets: Vec<(Option<usize>, Vec<usize>)> = mesh
        .node_sets()
        .iter()
        .map(|set| (set.label(), set.nodes().to_vec()))
        .collect();
    assert_eq!(sets, vec![(Some(1), vec![0, 2]), (Some(3), vec![3, 4])]);
    let side_set = mesh.side_sets().iter().next().unwrap();
    assert_eq!(
        (side_set.label(), side_set.sides()),
        (Some(9), &[(1, 0)][..])
    );
    let new = |node: usize| {
        [1, 2, 4, 5, 6]
            .iter()
            .position(|&left| left == node)
            .unwrap()
    };
    let expected: Vec<Vec<usize>> = faces
        .iter()
        .map(|face| face.iter().map(|&node| new(node)).collect())
        .collect();
    assert_eq!(side_set.faces(), &expected[..]);
}
