use super::super::{
    Arcs,
    test::{arcs, cuboid, cylinder, sphere, three_bores},
};
use crate::{
    geometry::{
        Coordinate,
        csg::{
            Boundary,
            ops::{Intersection, Union},
        },
    },
    math::{Quantity, Tensor},
};

fn degrees(found: &Arcs) -> Vec<usize> {
    let mut degrees = vec![0; found.vertices.len()];
    found
        .arcs
        .iter()
        .filter_map(|arc| arc.ends)
        .flatten()
        .for_each(|end| degrees[end] += 1);
    degrees
}

fn assert_joined(found: &Arcs) {
    found.arcs.iter().for_each(|arc| {
        if let Some([start, end]) = arc.ends {
            [(0.0, start), (1.0, end)]
                .into_iter()
                .for_each(|(fraction, vertex)| {
                    let gap = (found.point(arc, fraction) - &found.vertices[vertex]).norm();
                    assert!(gap < Quantity::new(1.0e-6), "an end is {gap:?} off");
                })
        }
    });
    found
        .vertices
        .iter()
        .enumerate()
        .for_each(|(index, vertex)| {
            found.vertices[index + 1..]
                .iter()
                .for_each(|other| assert!((vertex - other).norm() > Quantity::new(1.0e-6)))
        });
}

#[test]
fn a_box_has_its_corners() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&cuboid([0.0; 3], [1.0, 2.0, 3.0])?)?);
    assert_joined(&found);
    assert_eq!(degrees(&found), [3; 8]);
    found.vertices.iter().for_each(|vertex| {
        [1.0, 2.0, 3.0]
            .into_iter()
            .enumerate()
            .for_each(|(axis, side)| {
                let along = vertex[axis].value();
                assert!(along.abs() < 1.0e-12 || (along - side).abs() < 1.0e-12)
            })
    });
    Ok(())
}

#[test]
fn whole_loops_have_no_vertices() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&cylinder(
        [0.0; 3],
        [0.0, 0.0, 1.0],
        1.0,
        2.0,
    )?)?);
    assert!(found.vertices.is_empty());
    assert!(found.arcs.iter().all(|arc| arc.ends.is_none()));
    Ok(())
}

#[test]
fn three_bores_have_shared_vertices() -> Result<(), &'static str> {
    let boundary = three_bores()?;
    let found = arcs(&boundary);
    assert_joined(&found);
    assert!(degrees(&found).into_iter().all(|degree| degree > 1));
    found
        .vertices
        .iter()
        .for_each(|vertex| assert!(boundary.on_boundary(vertex)));
    Ok(())
}

#[test]
fn a_rounded_corner_of_a_box_is_placed_exactly() -> Result<(), &'static str> {
    let boundary = Boundary::new(&Intersection::new(
        cuboid([-1.0; 3], [1.0; 3])?,
        sphere([0.0; 3], 1.5)?,
    ))?;
    let found = arcs(&boundary);
    assert_joined(&found);
    assert_eq!(found.vertices.len(), 24);
    found
        .vertices
        .iter()
        .for_each(|vertex: &Coordinate<3>| assert!((vertex.norm().value() - 1.5).abs() < 1.0e-12));
    Ok(())
}

#[test]
fn a_step_has_its_corners() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Union::new(
        cuboid([0.0; 3], [2.0, 1.0, 1.0])?,
        cuboid([0.0; 3], [1.0, 1.0, 2.0])?,
    ))?);
    assert_joined(&found);
    let mut degrees = degrees(&found);
    degrees.sort();
    assert_eq!(
        degrees,
        [[3; 10].as_slice(), [4; 4].as_slice(), [5; 2].as_slice()].concat()
    );
    Ok(())
}
