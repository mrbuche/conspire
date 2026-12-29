use super::super::{
    Arcs,
    test::{arcs, cuboid, cylinder, sphere, three_bores},
};
use crate::{
    geometry::{
        Coordinate, Direction,
        csg::{
            Boundary,
            boundary::{HalfSpaces, Surface, ToHalfSpaces, curve::frame},
            ops::{Difference, Intersection, Union},
        },
    },
    math::Quantity,
};

fn loops(found: &Arcs) -> Vec<usize> {
    let mut loops = found
        .faces
        .iter()
        .map(|face| face.loops.len())
        .collect::<Vec<_>>();
    loops.sort();
    loops
}

fn euler(found: &Arcs) -> i64 {
    let rings = found.arcs.iter().filter(|arc| arc.ends.is_none()).count();
    let loops = loops(found).into_iter().sum::<usize>();
    found.vertices.len() as i64 - (found.arcs.len() - rings) as i64 + 2 * found.faces.len() as i64
        - loops as i64
}

#[test]
fn a_box_has_six_faces() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&cuboid([0.0; 3], [1.0, 2.0, 3.0])?)?);
    assert_eq!(loops(&found), [1; 6]);
    assert!(found.faces.iter().all(|face| face.loops[0].len() == 4));
    assert_eq!(euler(&found), 2);
    Ok(())
}

#[test]
fn a_ball_is_one_face_without_edges() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&sphere([0.0; 3], 1.0)?)?);
    assert_eq!(loops(&found), [0]);
    assert_eq!(euler(&found), 2);
    Ok(())
}

#[test]
fn the_side_of_a_rod_is_one_face_between_two_loops() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&cylinder(
        [0.0; 3],
        [0.0, 0.0, 1.0],
        0.5,
        20.0,
    )?)?);
    assert_eq!(loops(&found), [1, 1, 2]);
    assert_eq!(euler(&found), 2);
    Ok(())
}

#[test]
fn a_bore_through_a_box_makes_a_loop_in_two_of_its_faces() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Difference::new(
        cuboid([-1.0; 3], [1.0; 3])?,
        cylinder([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 0.5, 4.0)?,
    ))?);
    assert_eq!(loops(&found), [1, 1, 1, 1, 2, 2, 2]);
    assert_eq!(euler(&found), 0);
    Ok(())
}

#[test]
fn a_bore_through_a_ball_leaves_one_face_of_it() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Difference::new(
        sphere([0.0; 3], 1.0)?,
        cylinder([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 0.5, 4.0)?,
    ))?);
    assert_eq!(loops(&found), [2, 2]);
    assert_eq!(euler(&found), 0);
    Ok(())
}

#[test]
fn boxes_that_are_apart_have_faces_of_their_own() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Union::new(
        cuboid([0.0; 3], [1.0; 3])?,
        cuboid([2.0, 0.0, 0.0], [3.0, 1.0, 1.0])?,
    ))?);
    assert_eq!(loops(&found), [1; 12]);
    assert_eq!(euler(&found), 4);
    Ok(())
}

#[test]
fn three_bores_go_five_times_through() -> Result<(), &'static str> {
    let found = arcs(&three_bores()?);
    assert_eq!(loops(&found), [[2; 12].as_slice(), [6].as_slice()].concat());
    assert_eq!(euler(&found), -8);
    Ok(())
}

#[test]
fn a_cube_with_rounded_corners_has_one_face_of_each_corner() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Intersection::new(
        cuboid([-1.0; 3], [1.0; 3])?,
        sphere([0.0; 3], 1.5)?,
    ))?);
    assert_eq!(loops(&found), [1; 14]);
    assert_eq!(euler(&found), 2);
    Ok(())
}

#[test]
fn features_far_smaller_than_the_solid_keep_their_edges() -> Result<(), &'static str> {
    let block = || cuboid([-1.0; 3], [1.0; 3]);
    let bore = arcs(&Boundary::new(&Difference::new(
        block()?,
        cylinder([0.1, 0.2, -2.0], [0.0, 0.0, 1.0], 7.0e-5, 4.0)?,
    ))?);
    assert_eq!(loops(&bore), [1, 1, 1, 1, 2, 2, 2]);
    let pin = arcs(&Boundary::new(&Union::new(
        block()?,
        cylinder([0.1, 0.2, 0.0], [0.0, 0.0, 1.0], 5.0e-5, 2.0)?,
    ))?);
    assert_eq!(loops(&pin), [1, 1, 1, 1, 1, 1, 2, 2]);
    let bump = arcs(&Boundary::new(&Union::new(
        block()?,
        sphere([0.1, 0.2, 1.0], 7.0e-5)?,
    ))?);
    assert_eq!(loops(&bump), [1, 1, 1, 1, 1, 1, 2]);
    Ok(())
}

#[test]
fn a_whole_ball_is_a_face_wherever_other_surfaces_cross_it() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Union::new(
        sphere([0.0; 3], 0.5)?,
        cuboid([1.0, 0.0, 0.0], [2.0, 1.0, 0.32])?,
    ))?);
    assert_eq!(loops(&found), [0, 1, 1, 1, 1, 1, 1]);
    Ok(())
}

#[test]
fn a_hollow_in_a_box_is_a_face_turned_inward() -> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Difference::new(
        cuboid([-1.0; 3], [1.0; 3])?,
        sphere([0.0; 3], 0.5)?,
    ))?);
    assert_eq!(loops(&found), [0, 1, 1, 1, 1, 1, 1]);
    assert!(
        found
            .faces
            .iter()
            .any(|face| face.loops.is_empty() && face.flipped)
    );
    Ok(())
}

#[test]
fn a_line_of_contact_is_a_slit_in_a_face_and_bounds_none() -> Result<(), &'static str> {
    (0..48).try_for_each(|turn| {
        let (lean, around) = (0.7 * turn as f64, 2.4 * turn as f64);
        let up = Direction::const_from([
            lean.sin() * around.cos(),
            lean.sin() * around.sin(),
            lean.cos(),
        ]);
        let [along, across] = frame(&up);
        let out = |direction: &Direction<3>, away: f64| {
            Coordinate::from([0, 1, 2].map(|axis| direction[axis].value() * away))
        };
        let plane = |normal: Direction<3>, away: f64| {
            HalfSpaces::Inside(Surface::Plane {
                point: out(&normal, away),
                normal,
            })
        };
        let slab = |normal: &Direction<3>, half: f64| {
            [plane(normal.clone(), half), plane(normal * -1.0, half)]
        };
        let block = HalfSpaces::Intersection(
            [&along, &across, &up]
                .into_iter()
                .flat_map(|normal| slab(normal, 1.0))
                .collect(),
        );
        let rod = HalfSpaces::Intersection(
            slab(&along, 0.5)
                .into_iter()
                .chain([HalfSpaces::Inside(Surface::Cylinder {
                    point: out(&up, 1.25),
                    axis: along.clone(),
                    radius: Quantity::new(0.25),
                })])
                .collect(),
        );
        let found = arcs(&Boundary::new(&HalfSpaces::Union(vec![block, rod]))?);
        assert_eq!(loops(&found), [1, 1, 1, 1, 1, 1, 1, 1, 2], "at {turn}");
        Ok(())
    })
}

#[test]
fn an_edge_may_pass_anywhere_on_a_ball() -> Result<(), &'static str> {
    let cut = |across: f64, normal: [f64; 3]| {
        HalfSpaces::Inside(Surface::Plane {
            point: [0.0, 0.0, across].into(),
            normal: normal.into(),
        })
    };
    let found = arcs(&Boundary::new(&HalfSpaces::Intersection(vec![
        sphere([0.0; 3], 1.0)?.to_half_spaces()?,
        cut(1.0, [1.0, 0.0, 1.0]),
        cut(-0.5, [-1.0, 0.0, -1.0]),
    ]))?);
    assert_eq!(loops(&found), [1, 1, 2]);
    Ok(())
}

#[test]
fn faces_that_touch_at_a_corner_are_walked_apart_whichever_way_they_face()
-> Result<(), &'static str> {
    let found = arcs(&Boundary::new(&Difference::new(
        cuboid([-2.0, -2.0, -1.0], [2.0, 2.0, 1.0])?,
        Union::new(
            cuboid([-1.0, -1.0, 0.0], [0.0, 0.0, 2.0])?,
            cuboid([0.0, 0.0, 0.0], [1.0, 1.0, 2.0])?,
        ),
    ))?);
    let floors = found
        .faces
        .iter()
        .filter(|face| {
            face.loops.iter().flatten().all(|&(index, _)| {
                let arc = &found.arcs[index];
                [0.0, 1.0]
                    .iter()
                    .all(|&end| found.point(arc, end)[2].value().abs() < 1.0e-6)
            })
        })
        .map(|face| face.loops.iter().map(Vec::len).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    assert_eq!(floors, [vec![4], vec![4]]);
    Ok(())
}
