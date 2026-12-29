use super::super::{
    Arcs,
    test::{arcs, assert_loops, cuboid, cylinder, sphere, three_bores},
};
use crate::{
    geometry::{
        Coordinate,
        csg::{
            Boundary,
            boundary::{HalfSpaces, Surface, ToHalfSpaces},
            ops::{Difference, Intersection, Union},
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

fn assert_whole_edges(found: &Arcs) {
    degrees(found)
        .into_iter()
        .enumerate()
        .filter(|&(_, degree)| degree == 2)
        .for_each(|(vertex, _)| {
            let met = found
                .arcs
                .iter()
                .filter(|arc| arc.ends.is_some_and(|ends| ends.contains(&vertex)))
                .collect::<Vec<_>>();
            assert!(
                met.len() == 2 && (met[0].curve != met[1].curve || met[0].edge != met[1].edge),
                "one edge is in two at {:?}",
                found.vertices[vertex]
            )
        })
}

fn rings(found: &Arcs) -> usize {
    found.arcs.iter().filter(|arc| arc.ends.is_none()).count()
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
    assert_whole_edges(&found);
    assert_eq!(rings(&found), 12);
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
    assert_eq!(degrees(&found), [3; 12]);
    Ok(())
}

#[test]
fn edges_that_surfaces_pass_by_are_whole() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Union::new(
        Difference::new(
            cuboid([-1.0; 3], [1.0; 3])?,
            cylinder([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 0.5, 4.0)?,
        ),
        cuboid([0.2, 3.0, 3.0], [1.0, 4.0, 4.0])?,
    ))?);
    assert_joined(&found);
    assert_whole_edges(&found);
    assert_eq!(found.vertices.len(), 16);
    assert_eq!(found.arcs.len(), 26);
    assert_eq!(rings(&found), 2);
    Ok(())
}

#[test]
fn a_vertex_is_not_moved_to_where_a_surface_without_an_edge_there_crosses()
-> Result<(), &'static str> {
    let plane = |across, slope| {
        HalfSpaces::Inside(Surface::Plane {
            point: [across, 0.0, 0.0].into(),
            normal: [slope, 0.0, 1.0].into(),
        })
    };
    let block = cuboid([-1.0; 3], [1.0, 0.0, 0.0])?.to_half_spaces()?;
    let found = arcs(&Boundary::new(&HalfSpaces::Intersection(vec![
        block,
        plane(0.0, 1.0e-4),
        plane(4.0e-4, 2.0e-4),
    ]))?);
    let shallow = found
        .vertices
        .iter()
        .map(|vertex| vertex[0].value())
        .filter(|x| x.abs() < 0.01)
        .collect::<Vec<_>>();
    assert_eq!(shallow.len(), 4);
    shallow
        .into_iter()
        .for_each(|x| assert!(x.abs() < 1.0e-9 || (x - 8.0e-4).abs() < 1.0e-9, "{x}"));
    Ok(())
}

#[test]
fn surfaces_that_cross_at_a_shallow_angle_meet_at_the_same_vertices() -> Result<(), &'static str> {
    [1.0e-6, 1.0e-5, 3.0e-5].into_iter().try_for_each(|shift| {
        let found = Boundary::new(&Union::new(
            cylinder([0.0; 3], [0.0, 0.0, 1.0], 0.5, 1.0)?,
            cylinder([shift, 0.0, 0.3], [0.0, 0.0, 1.0], 0.5, 1.0)?,
        ))?
        .arcs();
        assert_loops(&found);
        assert_eq!(found.vertices.len(), 4, "at {shift}");
        let across = (0.25 - 0.25 * shift * shift).sqrt();
        found.vertices.iter().for_each(|vertex| {
            let [x, y, z] = [0, 1, 2].map(|axis| vertex[axis].value());
            assert!((x - 0.5 * shift).abs() < 1.0e-8, "{x} at {shift}");
            assert!((y.abs() - across).abs() < 1.0e-8, "{y} at {shift}");
            assert!((z - 0.3).abs() < 1.0e-8 || (z - 1.0).abs() < 1.0e-8);
        });
        Ok(())
    })
}

#[test]
fn ends_that_are_all_but_level_cross_where_their_rims_do() -> Result<(), &'static str> {
    let angle = 408.0_f64;
    let lean = [(1.7 * angle).cos() * 3.0e-5, (1.7 * angle).sin() * 3.0e-5];
    let found = Boundary::new(&Union::new(
        cylinder([0.0; 3], [0.0, 0.0, 1.0], 0.5, 1.0)?,
        cylinder(
            [0.39 * angle.cos(), 0.39 * angle.sin(), 0.0],
            [lean[0], lean[1], 1.0],
            0.5,
            1.0,
        )?,
    ))?
    .arcs();
    assert_loops(&found);
    Ok(())
}

#[test]
fn a_vertex_is_on_its_surfaces_more_closely_than_the_ends_of_edges_are_found()
-> Result<(), &'static str> {
    let boundary = Boundary::new(&Union::new(
        Difference::new(
            cylinder([0.0, -0.5, -0.25], [0.0, 0.0, 1.0], 0.75, 1.0)?,
            cylinder([-0.25, 0.5, -0.25], [1.0, 0.0, 0.0], 0.5, 1.5)?,
        ),
        cuboid([-0.25, 0.25, -0.5], [0.0, 0.5, -0.25])?,
    ))?;
    let found = arcs(&boundary);
    found.arcs.iter().for_each(|arc| {
        arc.ends.into_iter().flatten().for_each(|vertex| {
            let point = &found.vertices[vertex];
            arc.fins.iter().for_each(|fin| {
                let away = boundary.surfaces[fin.surface].distance(point).value();
                assert!(away.abs() < 1.0e-12, "{away} off at {point:?}")
            })
        })
    });
    Ok(())
}
