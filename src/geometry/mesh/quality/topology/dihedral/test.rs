use super::{dihedral_angles, largest, smallest};
use crate::{
    geometry::{Coordinate, predicates::test::Lcg},
    math::assert::{Assert, AssertionError},
};

fn angles_of(points: [[f64; 3]; 4]) -> Option<[f64; 6]> {
    let points = points.map(Coordinate::<3>::from);
    dihedral_angles(points.each_ref()).map(|angles| angles.map(|angle| angle.in_degrees()))
}

const REGULAR: [[f64; 3]; 4] = [
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
];
const CORNER: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

#[test]
fn the_angles_of_a_regular_tetrahedron_are_those_of_its_faces() -> Result<(), AssertionError> {
    let angles = angles_of(REGULAR).unwrap();
    angles.iter().try_for_each(|angle| {
        Assert::default().eq_within_tols(angle, &(1.0f64 / 3.0).acos().to_degrees())
    })
}

#[test]
fn the_corner_of_a_cube_has_three_right_angles_and_three_others() -> Result<(), AssertionError> {
    let angles = angles_of(CORNER).unwrap();
    [0, 1, 2]
        .into_iter()
        .try_for_each(|edge| Assert::default().eq_within_tols(angles[edge], &90.0))?;
    [3, 4, 5].into_iter().try_for_each(|edge| {
        Assert::default()
            .eq_within_tols(angles[edge], &(1.0f64 / 3.0f64.sqrt()).acos().to_degrees())
    })
}

#[test]
fn the_order_of_the_nodes_and_the_side_they_wind_do_not_matter() -> Result<(), AssertionError> {
    let mut angles = angles_of(CORNER).unwrap();
    let mut swapped = angles_of([CORNER[0], CORNER[2], CORNER[1], CORNER[3]]).unwrap();
    angles.sort_by(f64::total_cmp);
    swapped.sort_by(f64::total_cmp);
    angles
        .iter()
        .zip(&swapped)
        .try_for_each(|(angle, other)| Assert::default().eq_within_tols(angle, other))
}

#[test]
fn four_nodes_on_a_plane_have_no_angles() {
    let angles = angles_of([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ]);
    assert!(angles.is_none());
}

#[test]
fn a_face_with_no_area_has_no_angles() {
    let line = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    assert!(angles_of(line).is_none());
}

#[test]
fn a_sliver_has_an_angle_near_zero_and_one_near_a_half_turn() {
    let angles = angles_of([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.001],
    ])
    .unwrap();
    assert!(angles.iter().cloned().fold(f64::INFINITY, f64::min) < 1.0);
    assert!(angles.iter().cloned().fold(0.0, f64::max) > 179.0);
}

#[test]
fn each_edge_of_a_corner_with_unequal_legs_has_the_angle_of_its_own_faces()
-> Result<(), AssertionError> {
    let (a, b, c) = (1.0f64, 2.0f64, 3.0f64);
    let angles = angles_of([[0.0, 0.0, 0.0], [a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]]).unwrap();
    let across = |leg: f64, first: f64, second: f64| {
        (leg * first.hypot(second) / (first * second))
            .atan()
            .to_degrees()
    };
    let expected = [
        90.0,
        90.0,
        90.0,
        across(c, a, b),
        across(b, a, c),
        across(a, b, c),
    ];
    angles
        .iter()
        .zip(&expected)
        .try_for_each(|(angle, expected)| Assert::default().eq_within_tols(angle, expected))
}

#[test]
fn nodes_on_a_plane_have_angles_that_are_numbers() {
    let mut random = Lcg(7);
    for _ in 0..500 {
        let (u, v) = (
            [random.unit(), random.unit(), random.unit()],
            [random.unit(), random.unit(), random.unit()],
        );
        let point = |s: f64, t: f64| [0, 1, 2].map(|axis| s * u[axis] + t * v[axis]);
        let angles = angles_of([
            point(0.1, 0.9),
            point(0.7, 0.2),
            point(0.4, 0.4),
            point(0.9, 0.8),
        ]);
        assert!(angles.is_none_or(|angles| angles.iter().all(|angle| angle.is_finite())));
    }
}

#[test]
fn a_tetrahedron_with_a_volume_too_small_to_find_has_angles_that_are_not_good() {
    let angles = angles_of([
        [
            -0.5009543667318114,
            -0.3625491416904894,
            -0.06133380617382092,
        ],
        [
            -0.49828115281929886,
            -0.3753955447068804,
            -0.06525148896603072,
        ],
        [
            -0.49247740499551285,
            -0.37708982038071664,
            -0.0560643420566615,
        ],
        [
            -0.4948072370117899,
            -0.3681416952422349,
            -0.05416826026458417,
        ],
    ])
    .unwrap();
    assert!(angles.iter().cloned().fold(f64::INFINITY, f64::min) < 1.0);
    assert!(angles.iter().cloned().fold(0.0, f64::max) > 179.0);
}

#[test]
fn a_flat_tetrahedron_has_a_smallest_angle_of_zero_in_every_order_of_its_nodes() {
    let rectangle = [
        [32.46992111206055, 3.037839889526367, 113.59285736083984],
        [32.46992111206055, 1.767840027809143, 113.59285736083984],
        [34.48109817504883, 1.767840027809143, 113.91426086425781],
        [34.48109817504883, 3.037839889526367, 113.91426086425781],
    ];
    for order in 0..256 {
        let order = [0, 1, 2, 3].map(|slot| order >> (2 * slot) & 3);
        if (0..4).all(|node| order.contains(&node)) {
            let points = order.map(|node| Coordinate::<3>::from(rectangle[node]));
            assert_eq!(smallest(points.each_ref()).in_degrees(), 0.0, "{order:?}");
            assert_eq!(largest(points.each_ref()).in_degrees(), 180.0, "{order:?}");
        }
    }
}
