use crate::{
    geometry::mesh::{
        Smoothing, Weighting,
        tessellation::{
            Tessellation,
            from::test::{NORMALS, tessellation},
        },
        test::sphere,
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

#[test]
fn the_flat_faces_and_normals_are_those_of_every_block_in_order() {
    let tessellation = tessellation();
    let faces: Vec<&[usize]> = tessellation
        .mesh()
        .connectivities()
        .iter()
        .flatten()
        .collect();
    assert_eq!(tessellation.faces().len(), faces.len());
    tessellation
        .faces()
        .iter()
        .zip(&faces)
        .for_each(|(flat, face)| assert_eq!(flat.as_slice(), &face[..3]));
    assert_eq!(tessellation.flat_normals().len(), faces.len());
    tessellation
        .flat_normals()
        .iter()
        .zip(NORMALS.iter())
        .for_each(|(a, b)| assert_eq!(a, b))
}

#[test]
fn the_flat_normals_follow_the_surface_when_it_is_smoothed() {
    let mut tessellation = sphere(6, 12, 1.0);
    let before = tessellation.flat_normals().clone();
    tessellation
        .smooth(Smoothing::Laplace {
            iterations: 3,
            scale: 0.5,
            weighting: Weighting::Uniform,
            preserve_boundary: false,
            preserve_interfaces: false,
        })
        .unwrap();
    let after = tessellation.flat_normals();
    assert_eq!(after.len(), before.len());
    assert!(after.iter().zip(before.iter()).any(|(a, b)| a != b));
    after
        .iter()
        .zip(tessellation.normals().iter().flatten())
        .for_each(|(flat, kept)| assert_eq!(flat, kept));
}
