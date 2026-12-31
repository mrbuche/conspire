use super::{super::Tetrahedra, turned};
use crate::geometry::mesh::{Connectivity, Mesh};

const PAIR: [[usize; 4]; 2] = [[0, 1, 2, 3], [0, 2, 1, 4]];

fn mesh(tetrahedra: [[usize; 4]; 2], below: f64) -> Mesh<3> {
    (
        vec![Connectivity::Tetrahedral(tetrahedra.to_vec().into())],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, below],
        ]
        .into(),
    )
        .into()
}

fn repairable(tetrahedra: [[usize; 4]; 2], below: f64) -> bool {
    Tetrahedra::from_mesh(&mesh(tetrahedra, below))
        .unwrap()
        .is_repairable()
}

fn swapped([a, b, c, d]: [usize; 4]) -> [usize; 4] {
    [b, a, c, d]
}

#[test]
fn a_face_is_turned_the_other_way_when_two_of_its_nodes_are_swapped() {
    let nodes = [4, 7, 2, 9];
    for opposite in 0..3 {
        let mut other = nodes;
        let [first, second] = [(opposite + 1) % 4, (opposite + 2) % 4];
        other.swap(first, second);
        assert_ne!(turned(&nodes, opposite), turned(&other, opposite));
    }
}

#[test]
fn a_mesh_can_be_repaired_where_it_is_numbered_one_way_and_its_volume_is_positive() {
    assert!(repairable(PAIR, -1.0));
    assert!(repairable(PAIR, 0.5));
    assert!(!repairable([PAIR[0], swapped(PAIR[1])], -1.0));
    assert!(!repairable(PAIR.map(swapped), -1.0));
}

#[test]
fn what_is_put_in_fits_where_every_face_is_numbered_as_it_must_be() {
    let tetrahedra = Tetrahedra::new(PAIR.to_vec()).unwrap();
    let mut three = [[0, 1, 3, 4], [1, 2, 3, 4], [2, 0, 3, 4]];
    let fits = |new: &[[usize; 4]]| tetrahedra.fits(&[0, 1], new);
    assert!(fits(&PAIR));
    assert!(!fits(&PAIR.map(swapped)));
    let found = fits(&three);
    three = three.map(swapped);
    assert_ne!(found, fits(&three));
}
