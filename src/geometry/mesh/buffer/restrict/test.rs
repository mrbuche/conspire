use crate::{
    geometry::{
        Coordinates,
        mesh::{
            Connectivities, Connectivity, Fitting, Mesh, buffer::targeted::test::oblique_ridge,
        },
    },
    math::{Quantity, assert::AssertionError},
};
use core::array::from_fn;

fn in_two_blocks(mesh: Mesh<3>, first: usize) -> Mesh<3> {
    let hexes: Vec<[usize; 8]> = mesh
        .iter()
        .flatten()
        .map(|hex| from_fn(|i| hex[i]))
        .collect();
    let (_, coordinates) = mesh.into();
    let blocks = vec![
        Connectivity::Hexahedral(hexes[..first].to_vec().into()),
        Connectivity::Hexahedral(hexes[first..].to_vec().into()),
    ];
    (Connectivities::from((blocks, vec![3, 7])), coordinates).into()
}

fn points(mesh: &Mesh<3>) -> Vec<Vec<[u64; 3]>> {
    mesh.iter()
        .flatten()
        .map(|hex| {
            hex.iter()
                .map(|&node| from_fn(|i| mesh.coordinates()[node][i].value().to_bits()))
                .collect()
        })
        .collect()
}

#[test]
fn restrict_removes_the_same_hexahedra_from_two_blocks_as_from_one() -> Result<(), AssertionError> {
    let target = oblique_ridge(40.0_f64.to_radians());
    let trimmed = || {
        let (mut mesh, _) = target.lattice_background(Quantity::new(0.2)).unwrap();
        target.trim(&mut mesh).unwrap();
        mesh
    };
    let mut one = trimmed();
    let before = one.number_of_elements();
    one.restrict()?;
    assert!(one.number_of_elements() < before);
    let mut two = in_two_blocks(trimmed(), before / 2);
    two.restrict()?;
    assert_eq!(two.block_labels(), Some([3, 7].as_slice()));
    assert_eq!(two.number_of_element_blocks(), 2);
    assert_eq!(points(&two), points(&one));
    Ok(())
}

#[test]
fn restrict_breaks_vertex_pinch() -> Result<(), AssertionError> {
    let coordinates = Coordinates::from(vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [2.0, 1.0, 1.0],
        [2.0, 2.0, 1.0],
        [1.0, 2.0, 1.0],
        [1.0, 1.0, 2.0],
        [2.0, 1.0, 2.0],
        [2.0, 2.0, 2.0],
        [1.0, 2.0, 2.0],
    ]);
    let connectivities = vec![Connectivity::Hexahedral(
        vec![[0, 1, 2, 3, 4, 5, 6, 7], [6, 8, 9, 10, 11, 12, 13, 14]].into(),
    )];
    let mut mesh = Mesh::from((connectivities, coordinates));
    mesh.restrict()?;
    assert_eq!(mesh.number_of_elements(), 1);
    Ok(())
}

#[test]
fn restrict_leaves_manifold_mesh_untouched() -> Result<(), AssertionError> {
    let coordinates = Coordinates::from(vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 0.0, 1.0],
        [2.0, 1.0, 1.0],
    ]);
    let connectivities = vec![Connectivity::Hexahedral(
        vec![[0, 1, 2, 3, 4, 5, 6, 7], [1, 8, 9, 2, 5, 10, 11, 6]].into(),
    )];
    let mut mesh = Mesh::from((connectivities, coordinates));
    mesh.restrict()?;
    assert_eq!(mesh.number_of_elements(), 2);
    Ok(())
}

#[test]
fn restrict_rejects_a_block_of_another_kind() {
    let coordinates = Coordinates::from(vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]);
    let connectivities = vec![Connectivity::Tetrahedral(vec![[0, 1, 2, 3]].into())];
    let mut mesh = Mesh::from((connectivities, coordinates));
    assert_eq!(mesh.restrict(), Err("restrict requires hexahedral blocks"));
}

#[test]
fn the_buffers_reject_two_blocks() {
    let target = oblique_ridge(40.0_f64.to_radians());
    let two = || {
        let (mut mesh, _) = target.lattice_background(Quantity::new(0.2)).unwrap();
        target.trim(&mut mesh).unwrap();
        in_two_blocks(mesh, 1)
    };
    let rejected = Some("buffer_hexes requires a single hexahedral block");
    assert_eq!(two().buffer_hexes(&target, Fitting::Soft).err(), rejected);
    assert_eq!(
        two()
            .buffer_hexes_targeted(&target, Fitting::Soft, 0.1)
            .err(),
        rejected
    );
}

#[test]
fn buffer_tets_rejects_two_blocks() {
    let target = oblique_ridge(40.0_f64.to_radians());
    let (mesh, _) = target.lattice_tet_background(Quantity::new(0.2)).unwrap();
    let tets: Vec<[usize; 4]> = mesh
        .iter()
        .flatten()
        .map(|tet| from_fn(|i| tet[i]))
        .collect();
    let (_, coordinates) = mesh.into();
    let blocks = vec![
        Connectivity::Tetrahedral(tets[..1].to_vec().into()),
        Connectivity::Tetrahedral(tets[1..].to_vec().into()),
    ];
    let two: Mesh<3> = (blocks, coordinates).into();
    assert_eq!(
        two.buffer_tets(&target, Fitting::Soft).err(),
        Some("buffer_tets requires a single tetrahedral block")
    );
}
