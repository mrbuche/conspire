use super::{is_worst, orientation, set};
use crate::{
    geometry::{Coordinates, mesh::quality::topology::adjacency::Tetrahedra},
    units::Angle,
};
use core::cmp::Ordering;

fn corner() -> Coordinates<3> {
    vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, -1.0],
    ]
    .into()
}

#[test]
fn four_nodes_are_turned_one_way_or_the_other_or_not_at_all() {
    let points = corner();
    assert_eq!(orientation(&points, [0, 1, 2, 3]), Ordering::Less);
    assert_eq!(orientation(&points, [0, 2, 1, 3]), Ordering::Greater);
    assert_eq!(orientation(&points, [0, 1, 2, 4]), Ordering::Equal);
}

#[test]
fn tetrahedra_have_a_way_if_they_are_all_turned_alike_and_have_volume() {
    let points = corner();
    let alike = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 2, 1, 5]]).unwrap();
    assert_eq!(alike.way(&points, &[0]), Some(Ordering::Less));
    assert_eq!(alike.way(&points, &[1]), Some(Ordering::Less));
    let opposed = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 5]]).unwrap();
    assert_eq!(opposed.way(&points, &[0]), Some(Ordering::Less));
    assert_eq!(opposed.way(&points, &[1]), Some(Ordering::Greater));
    assert_eq!(opposed.way(&points, &[0, 1]), None);
    let flat = Tetrahedra::new(vec![[0, 1, 2, 4]]).unwrap();
    assert_eq!(flat.way(&points, &[0]), None);
}

#[test]
fn the_angle_of_a_slot_is_set_where_there_is_one_or_after_the_others() {
    let mut angles = vec![Angle::degrees(1.0)];
    set(&mut angles, 0, Angle::degrees(5.0));
    assert_eq!(angles, vec![Angle::degrees(5.0)]);
    set(&mut angles, 3, Angle::degrees(7.0));
    assert_eq!(angles.len(), 4);
    assert_eq!(angles[3], Angle::degrees(7.0));
}

#[test]
fn the_worst_of_some_slots_is_the_one_with_the_smallest_angle_and_the_lowest_if_equal() {
    let angles = [10.0, 5.0, 5.0, 20.0].map(Angle::degrees);
    let among = [0, 1, 2, 3];
    assert!(!is_worst(&angles, 0, among));
    assert!(is_worst(&angles, 1, among));
    assert!(!is_worst(&angles, 2, among));
    assert!(!is_worst(&angles, 3, among));
    assert!(is_worst(&angles, 0, [0, 3]));
}

#[test]
fn the_angles_are_those_of_the_tetrahedra_in_the_places_of_their_slots() {
    let points = corner();
    let mut tetrahedra = Tetrahedra::new(vec![[0, 1, 2, 3], [0, 1, 2, 4]]).unwrap();
    let angles = tetrahedra.angles(&points);
    assert_eq!(angles.len(), 2);
    (0..2).for_each(|slot| assert_eq!(angles[slot], tetrahedra.angle(&points, slot)));
    assert!(angles[0] > Angle::radians(0.0));
    assert_eq!(tetrahedra.smallest(&angles), Angle::radians(0.0));
    tetrahedra.remove(1);
    assert_eq!(tetrahedra.smallest(&angles), angles[0]);
}
