use crate::math::assert::Assert;
use crate::{
    geometry::{
        Coordinates,
        mesh::{
            Connectivity,
            tessellation::{
                Tessellation,
                from::test::{NORMALS, tessellation},
            },
            test::{CONNECTIVITY, COORDINATES},
        },
    },
    io::Write,
    math::{Tensor, assert::AssertionError},
};

use super::Stl;
use std::fs::{metadata, read, read_to_string};

#[test]
fn consistency() -> Result<(), AssertionError> {
    let tessellation = tessellation();
    match &tessellation.mesh().connectivities()[0] {
        Connectivity::Triangular(triangles) => {
            assert!(triangles.iter().eq(CONNECTIVITY.iter()))
        }
        _ => panic!("expected Triangular block"),
    }
    let coords_expected = Coordinates::from(COORDINATES);
    Assert::eq(tessellation.mesh().coordinates(), &coords_expected)?;
    tessellation.normals()[0]
        .iter()
        .zip(NORMALS.iter())
        .try_for_each(|(a, b)| Assert::eq(a, b))?;
    Ok(tessellation.write(Stl::Binary("target/foo.stl"))?)
}

#[test]
fn ascii() -> Result<(), AssertionError> {
    tessellation().write(Stl::Ascii("target/foo_ascii.stl"))?;
    let contents = read_to_string("target/foo_ascii.stl")?;
    assert!(contents.starts_with("solid conspire\n"));
    assert!(contents.ends_with("endsolid conspire\n"));
    assert_eq!(contents.matches("facet normal").count(), CONNECTIVITY.len());
    assert_eq!(contents.matches("vertex").count(), 3 * CONNECTIVITY.len());
    Ok(())
}

#[test]
fn binary_is_not_detected_as_ascii() -> Result<(), AssertionError> {
    tessellation().write(Stl::Binary("target/foo_binary.stl"))?;
    assert_eq!(
        metadata("target/foo_binary.stl")?.len(),
        84 + 50 * CONNECTIVITY.len() as u64
    );
    Ok(())
}

#[test]
fn a_facet_with_no_area_is_written_with_a_zero_normal() -> Result<(), AssertionError> {
    let line = Tessellation::from((
        vec![[0, 1, 2]],
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
    ));
    line.write(Stl::Ascii("target/write_degenerate_ascii.stl"))?;
    line.write(Stl::Binary("target/write_degenerate_binary.stl"))?;
    let contents = read_to_string("target/write_degenerate_ascii.stl")?;
    assert!(contents.contains("facet normal 0 0 0\n"), "{contents}");
    let bytes = read("target/write_degenerate_binary.stl")?;
    assert_eq!(bytes[84..96], [0; 12]);
    Ok(())
}
