use crate::{
    geometry::mesh::{Connectivity, Mesh, MeshError},
    math::assert::{Assert, AssertionError},
    units::Angle,
};

fn mesh(coordinates: Vec<[f64; 3]>) -> Mesh<3> {
    (
        vec![Connectivity::Tetrahedral(
            vec![[0, 1, 2, 3], [0, 1, 2, 4]].into(),
        )],
        coordinates.into(),
    )
        .into()
}

#[test]
fn the_angles_of_each_tetrahedron_are_given_in_the_order_of_the_elements()
-> Result<(), AssertionError> {
    let mesh = mesh(vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]);
    let minimum = mesh.minimum_dihedral_angles().unwrap();
    let maximum = mesh.maximum_dihedral_angles().unwrap();
    assert_eq!(minimum.len(), 2);
    Assert::default().eq_within_tols(
        minimum[0],
        &Angle::degrees((1.0f64 / 3.0f64.sqrt()).acos().to_degrees()),
    )?;
    Assert::default().eq_within_tols(minimum[1], &minimum[0])?;
    Assert::default().eq_within_tols(maximum[0], &Angle::degrees(90.0))?;
    Assert::default().eq_within_tols(maximum[1], &maximum[0])
}

#[test]
fn a_tetrahedron_with_no_volume_is_the_worst() {
    let mesh = mesh(vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]);
    assert_eq!(
        mesh.minimum_dihedral_angles().unwrap()[0],
        Angle::degrees(0.0)
    );
    assert_eq!(
        mesh.maximum_dihedral_angles().unwrap()[0],
        Angle::degrees(180.0)
    );
}

#[test]
fn a_mesh_of_anything_but_tetrahedra_has_no_angles() {
    let mesh = Mesh::from((
        vec![Connectivity::Triangular(vec![[0, 1, 2]].into())],
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
    ));
    assert!(matches!(
        mesh.minimum_dihedral_angles(),
        Err(MeshError::TetrahedraRequired)
    ));
    assert!(matches!(
        mesh.maximum_dihedral_angles(),
        Err(MeshError::TetrahedraRequired)
    ));
}

#[test]
fn a_tetrahedron_with_a_face_of_no_area_is_the_worst() {
    let mesh = mesh(vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]);
    assert_eq!(
        mesh.minimum_dihedral_angles().unwrap(),
        vec![Angle::degrees(0.0); 2]
    );
    assert_eq!(
        mesh.maximum_dihedral_angles().unwrap(),
        vec![Angle::degrees(180.0); 2]
    );
}
