use crate::{
    geometry::mesh::tessellation::{
        Tessellation,
        from::test::{NORMALS, tessellation},
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
};

#[test]
fn diagonal() -> Result<(), AssertionError> {
    let triangle = Tessellation::from((
        vec![[0, 1, 2]],
        vec![[1.0, 1.0, 1.0], [4.0, 1.0, 1.0], [1.0, 5.0, 13.0]],
    ));
    Assert::default().eq_within_tols(triangle.diagonal(), &Quantity::new(13.0))
}

#[test]
fn diagonal_of_nothing() {
    let nothing = Tessellation::from((Vec::new(), Vec::<[f64; 3]>::new()));
    assert_eq!(nothing.diagonal(), Quantity::default())
}

#[test]
fn mesh() {
    let tessellation = tessellation();
    let _ = tessellation.mesh();
}

#[test]
fn normals() {
    let tess = tessellation();
    let normals = tess.normals();
    normals[0]
        .iter()
        .zip(NORMALS.iter())
        .for_each(|(a, b)| assert_eq!(a, b))
}
