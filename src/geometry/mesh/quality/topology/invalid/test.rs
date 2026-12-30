use super::InvalidTetrahedra;
use crate::{
    geometry::mesh::{Connectivity, Improvement, Mesh, MeshError, SideSet, SideSets},
    units::Angle,
};

const NONE: InvalidTetrahedra = InvalidTetrahedra {
    inverted: Some(0),
    flat: 0,
};

const ONE_FLAT: InvalidTetrahedra = InvalidTetrahedra {
    inverted: Some(0),
    flat: 1,
};

fn nodes() -> Vec<[usize; 4]> {
    vec![
        [0, 1, 2, 4],
        [0, 2, 3, 4],
        [1, 0, 3, 5],
        [2, 1, 3, 5],
        [0, 1, 3, 2],
    ]
}

fn quad(height: f64, tetrahedra: Vec<[usize; 4]>) -> Mesh<3> {
    (
        vec![Connectivity::Tetrahedral(tetrahedra.into())],
        vec![
            [-1.0, -1.0, height],
            [1.0, -1.0, -height],
            [1.0, 1.0, height],
            [-1.0, 1.0, -height],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
        .into(),
    )
        .into()
}

#[test]
fn the_invalid_tetrahedra_are_listed_by_number() -> Result<(), MeshError> {
    assert!(quad(0.1, nodes()).invalid_tetrahedra()?.is_empty());
    assert_eq!(quad(0.0, nodes()).invalid_tetrahedra()?, vec![4]);
    assert!(!quad(-0.1, nodes()).invalid_tetrahedra()?.is_empty());
    Ok(())
}

#[test]
fn what_each_change_takes_out_is_reported() -> Result<(), MeshError> {
    let count = quad(-0.1, nodes()).invalid_tetrahedra()?.len();
    let report = quad(-0.1, nodes()).flip_tetrahedra()?;
    assert_eq!(report.invalid_before.inverted, Some(count));
    assert_eq!(report.invalid_after, NONE);
    let report = quad(0.0, nodes()).insert_vertices(Angle::degrees(0.0))?;
    assert_eq!(report.invalid_before, ONE_FLAT);
    assert_eq!(report.invalid_after, ONE_FLAT);
    let report = quad(0.0, nodes()).improve_tetrahedra(Improvement::default())?;
    assert_eq!(report.invalid_before, ONE_FLAT);
    assert_eq!(report.invalid_after, NONE);
    Ok(())
}

#[test]
fn what_cannot_be_taken_out_is_reported() -> Result<(), MeshError> {
    let mut mesh = quad(0.0, nodes());
    mesh.set_side_sets(SideSets::from(vec![SideSet::new(vec![(4, 0)])]));
    let report = mesh.improve_tetrahedra(Improvement::default())?;
    assert_eq!(report.invalid_after, ONE_FLAT);
    assert_eq!(mesh.invalid_tetrahedra()?, vec![4]);
    Ok(())
}

#[test]
fn inverted_ones_are_not_counted_where_they_cannot_be_told() -> Result<(), MeshError> {
    let mut tetrahedra = nodes();
    tetrahedra[0].swap(0, 1);
    let mut mesh = quad(0.0, tetrahedra);
    assert_eq!(mesh.invalid_tetrahedra()?, vec![4]);
    let report = mesh.flip_tetrahedra()?;
    assert_eq!(report.invalid_before.inverted, None);
    assert_eq!(report.invalid_before.flat, 1);
    Ok(())
}
