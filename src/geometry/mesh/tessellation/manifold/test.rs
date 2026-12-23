use super::Manifold;
use crate::{
    geometry::{
        Coordinate,
        mesh::{
            Tessellation, Watertight,
            test::{CONNECTIVITY, COORDINATES, cuboid},
        },
    },
    math::assert::AssertionError,
};

fn disk() -> (Vec<[usize; 3]>, Vec<Coordinate<3>>) {
    let coordinates = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ]
    .map(Coordinate::from)
    .to_vec();
    (
        vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
        coordinates,
    )
}

fn tessellation(faces: Vec<[usize; 3]>, coordinates: Vec<Coordinate<3>>) -> Tessellation {
    (faces, coordinates).into()
}

fn flipped(face: [usize; 3]) -> [usize; 3] {
    [face[0], face[2], face[1]]
}

#[test]
fn open_and_closed_surfaces_are_manifold() {
    let (faces, coordinates) = disk();
    assert!(Manifold::try_from(tessellation(faces, coordinates)).is_ok());
    let mut open = CONNECTIVITY.to_vec();
    open.pop();
    assert!(Manifold::try_from(tessellation(open, COORDINATES.to_vec())).is_ok());
    assert!(Manifold::try_from(cuboid([0.0; 3], [1.0; 3])).is_ok());
}

#[test]
fn a_flipped_face_is_not() {
    let (mut faces, coordinates) = disk();
    faces[1] = flipped(faces[1]);
    let Err(defects) = Manifold::try_from(tessellation(faces, coordinates)) else {
        panic!("faces that disagree were accepted")
    };
    assert_eq!(defects.inconsistent_edges.len(), 2);
    assert!(defects.boundary_edges.is_empty());
}

#[test]
fn a_third_face_on_an_edge_is_not() {
    let (mut faces, mut coordinates) = disk();
    coordinates.push([0.5, 0.5, 1.0].into());
    faces.push([0, 1, 5]);
    let Err(defects) = Manifold::try_from(tessellation(faces, coordinates)) else {
        panic!("a branching surface was accepted")
    };
    assert_eq!(defects.non_manifold_edges.len(), 1);
}

#[test]
fn triangles_meeting_at_a_point_alone_are_not() {
    let (mut faces, coordinates) = disk();
    faces.remove(2);
    faces.remove(0);
    let Err(defects) = Manifold::try_from(tessellation(faces, coordinates)) else {
        panic!("a pinched surface was accepted")
    };
    assert_eq!(defects.non_manifold_vertices, vec![0]);
}

#[test]
fn a_sheet_that_crosses_itself_is_not() {
    let (mut faces, mut coordinates) = disk();
    coordinates
        .extend([[0.5, 0.25, -1.0], [0.25, 0.5, -1.0], [0.25, 0.25, 1.0]].map(Coordinate::from));
    faces.push([5, 6, 7]);
    let Err(defects) = Manifold::try_from(tessellation(faces, coordinates)) else {
        panic!("a crossing surface was accepted")
    };
    assert!(!defects.self_intersections.is_empty());
}

#[test]
fn a_watertight_surface_converts_both_ways() -> Result<(), AssertionError> {
    let watertight = Watertight::try_from(cuboid([0.0; 3], [1.0; 3]))?;
    Watertight::try_from(Manifold::from(watertight))?;
    Ok(())
}

#[test]
fn an_open_or_inside_out_manifold_is_not_watertight() -> Result<(), AssertionError> {
    let (faces, coordinates) = disk();
    let Err(defects) = Watertight::try_from(Manifold::try_from(tessellation(faces, coordinates))?)
    else {
        panic!("an open surface was accepted")
    };
    assert_eq!(defects.boundary_edges.len(), 4);
    let inverted = CONNECTIVITY.iter().copied().map(flipped).collect();
    let inverted = Manifold::try_from(tessellation(inverted, COORDINATES.to_vec()))?;
    let Err(defects) = Watertight::try_from(inverted) else {
        panic!("an inside-out surface was accepted")
    };
    assert_eq!(defects.inward_shells, vec![0]);
    Ok(())
}
