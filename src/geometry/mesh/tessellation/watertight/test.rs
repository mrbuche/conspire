use super::{Defects, Watertight};
use crate::{
    geometry::{
        Coordinate, Direction,
        mesh::{
            Tessellation,
            test::{CONNECTIVITY, COORDINATES, cuboid, mesh, sphere},
        },
        oracle::{SolidOracle, SurfaceOracle, halved_crossing},
        predicates::test::Lcg,
    },
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
    units::{Length, Volume},
};
use std::{sync::Barrier, thread::scope};

fn tessellation(faces: Vec<[usize; 3]>, coordinates: Vec<Coordinate<3>>) -> Tessellation {
    (faces, coordinates).into()
}

fn cube(faces: Vec<[usize; 3]>) -> Tessellation {
    tessellation(faces, COORDINATES.to_vec())
}

fn unit() -> Vec<[usize; 3]> {
    CONNECTIVITY.to_vec()
}

fn flipped(face: [usize; 3]) -> [usize; 3] {
    [face[0], face[2], face[1]]
}

#[test]
fn a_cube_has_no_defects() -> Result<(), AssertionError> {
    let defects = cube(unit()).defects();
    assert!(defects.is_empty(), "{defects:?}");
    Assert::default().eq_within_tols(
        cube(unit()).enclosed_volume(),
        &Quantity::<Volume>::new(1.0),
    )
}

#[test]
fn a_missing_face_leaves_boundary_edges() {
    let mut faces = unit();
    faces.pop();
    let defects = cube(faces).defects();
    assert_eq!(defects.boundary_edges.len(), 3);
    assert!(defects.non_manifold_edges.is_empty());
    assert!(defects.inconsistent_edges.is_empty());
    assert!(!defects.is_empty());
}

#[test]
fn a_flipped_face_is_inconsistent_but_not_open() {
    let mut faces = unit();
    faces[4] = flipped(faces[4]);
    let defects = cube(faces).defects();
    assert_eq!(defects.inconsistent_edges.len(), 3);
    assert!(defects.boundary_edges.is_empty());
}

#[test]
fn a_cube_turned_inside_out_is_only_inward() {
    let faces = unit().into_iter().map(flipped).collect();
    let defects = cube(faces).defects();
    assert_eq!(defects.inward_shells, vec![0]);
    assert!(defects.boundary_edges.is_empty());
    assert!(defects.non_manifold_edges.is_empty());
    assert!(defects.non_manifold_vertices.is_empty());
    assert!(defects.inconsistent_edges.is_empty());
    assert!(defects.self_intersections.is_empty());
}

#[test]
fn a_third_face_on_an_edge_is_non_manifold() {
    let mut faces = unit();
    let mut coordinates = COORDINATES.to_vec();
    coordinates.push([0.5, -1.0, -1.0].into());
    faces.push([0, 1, 8]);
    let defects = tessellation(faces, coordinates).defects();
    let edges: Vec<[usize; 2]> = defects
        .non_manifold_edges
        .iter()
        .map(|&[a, b]| [a.min(b), a.max(b)])
        .collect();
    assert_eq!(edges, vec![[0, 1]]);
}

#[test]
fn cubes_meeting_at_a_vertex_pinch() {
    let mut faces = unit();
    let mut coordinates = COORDINATES.to_vec();
    let other = cuboid([1.0; 3], [2.0; 3]);
    let remap: Vec<usize> = (0..8)
        .map(|node| {
            if node == 0 {
                6
            } else {
                coordinates.push(other.mesh().coordinates()[node].clone());
                coordinates.len() - 1
            }
        })
        .collect();
    faces.extend(CONNECTIVITY.iter().map(|face| face.map(|node| remap[node])));
    let defects = tessellation(faces, coordinates).defects();
    assert_eq!(defects.non_manifold_vertices, vec![6]);
    assert!(defects.boundary_edges.is_empty());
}

#[test]
fn overlapping_cubes_in_one_tessellation_intersect_themselves() {
    let mut faces = unit();
    let mut coordinates = COORDINATES.to_vec();
    let other = cuboid([0.5; 3], [1.5; 3]);
    coordinates.extend(other.mesh().coordinates().iter().cloned());
    faces.extend(CONNECTIVITY.iter().map(|face| face.map(|node| node + 8)));
    let defects = tessellation(faces, coordinates).defects();
    assert!(!defects.self_intersections.is_empty());
    assert!(defects.boundary_edges.is_empty());
    assert!(defects.inward_shells.is_empty());
}

#[test]
fn a_face_doubled_back_inside_a_cube_intersects_itself() {
    let mut faces = unit();
    let mut coordinates = COORDINATES.to_vec();
    coordinates
        .extend([[0.25, 0.25, 0.5], [0.75, 0.25, 0.5], [0.25, 0.75, 0.5]].map(Coordinate::from));
    faces.extend([[8, 9, 10], flipped([8, 9, 10])]);
    let defects = tessellation(faces, coordinates).defects();
    assert_eq!(defects.self_intersections, vec![[12, 13]]);
    assert!(defects.degenerate_faces.is_empty());
    assert!(defects.boundary_edges.is_empty());
    assert!(defects.non_manifold_edges.is_empty());
    assert!(defects.non_manifold_vertices.is_empty());
    assert!(defects.inconsistent_edges.is_empty());
    assert!(defects.inward_shells.is_empty());
}

#[test]
fn a_face_with_no_area_is_degenerate_and_leaves_its_neighbors_touching() {
    let mut faces = unit();
    let mut coordinates = COORDINATES.to_vec();
    let [a, b, _] = faces[0];
    let (neighbor, apex) = faces
        .iter()
        .enumerate()
        .find_map(|(index, face)| {
            (0..3)
                .find(|&i| face[i] == b && face[(i + 1) % 3] == a)
                .map(|i| (index, face[(i + 2) % 3]))
        })
        .expect("the cube is closed");
    let middle = coordinates.len();
    coordinates.push((&coordinates[a] + &coordinates[b]) * 0.5);
    faces[neighbor] = [b, middle, apex];
    faces.extend([[middle, a, apex], [b, a, middle]]);
    let defects = tessellation(faces, coordinates).defects();
    assert_eq!(defects.degenerate_faces, vec![13]);
    let mut touching = defects.self_intersections.clone();
    touching.sort_unstable();
    assert_eq!(touching, vec![[0, neighbor], [0, 12]]);
    assert!(defects.boundary_edges.is_empty());
    assert!(defects.non_manifold_edges.is_empty());
    assert!(defects.non_manifold_vertices.is_empty());
    assert!(defects.inconsistent_edges.is_empty());
    assert!(defects.inward_shells.is_empty());
}

#[test]
fn watertight_accepts_closed_surfaces() {
    assert!(Watertight::try_from(cuboid([0.0; 3], [1.0; 3])).is_ok());
    assert!(Watertight::try_from(sphere(8, 16, 1.0)).is_ok());
}

#[test]
fn watertight_rejects_a_flipped_face_and_an_inside_out_surface() {
    let mut faces = unit();
    faces[4] = flipped(faces[4]);
    assert!(Watertight::try_from(cube(faces)).is_err());
    assert!(Watertight::try_from(cube(unit().into_iter().map(flipped).collect())).is_err());
}

#[test]
fn watertight_returns_the_defects_of_an_open_surface() {
    let mut faces = unit();
    faces.pop();
    let Err(defects): Result<Watertight, Defects> = cube(faces).try_into() else {
        panic!("an open surface was accepted")
    };
    assert_eq!(defects.boundary_edges.len(), 3);
}

#[test]
fn watertight_gives_the_tessellation_back() {
    let watertight = Watertight::try_from(cuboid([0.0; 3], [1.0; 3])).unwrap();
    assert_eq!(watertight.tessellation().mesh().number_of_nodes(), 8);
    assert_eq!(watertight.into_inner().mesh().number_of_nodes(), 8);
}

fn cube_solid() -> Watertight {
    Tessellation::from(mesh()).try_into().unwrap()
}

fn box_distance(point: [f64; 3]) -> Quantity<Length> {
    let q = point.map(|x| (x - 0.5).abs() - 0.5);
    let outside = q
        .map(|x| x.max(0.0))
        .iter()
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    Length::meters(outside + q.iter().cloned().fold(f64::NEG_INFINITY, f64::max).min(0.0))
}

const POINTS: [[f64; 3]; 9] = [
    [0.5, 0.5, 0.5],
    [0.2, 0.4, 0.6],
    [0.9, 0.5, 0.3],
    [1.5, 0.5, 0.5],
    [-0.3, 0.5, 0.5],
    [0.5, 2.0, 0.5],
    [1.5, 1.5, 1.5],
    [-0.2, 1.3, 0.4],
    [0.5, 0.5, -0.7],
];

#[test]
fn signed_distance_matches_box() -> Result<(), AssertionError> {
    let cube = cube_solid();
    POINTS.iter().try_for_each(|&point| {
        Assert::default().eq_within_tols(cube.signed_distance(&point.into()), &box_distance(point))
    })
}

#[test]
fn project_lands_on_the_boundary_at_the_distance() -> Result<(), AssertionError> {
    let cube = cube_solid();
    POINTS.iter().try_for_each(|&point| {
        let point = Coordinate::from(point);
        let projection = cube.project(&point).unwrap();
        assert!(projection.exact);
        let projected = projection.point;
        Assert::default().eq_within_tols(cube.signed_distance(&projected), &Length::meters(0.0))?;
        Assert::default().eq_within_tols(
            (&projected - &point).norm(),
            &cube.signed_distance(&point).abs(),
        )
    })
}

#[test]
fn sign_is_negative_inside_and_positive_outside() -> Result<(), AssertionError> {
    let cube = cube_solid();
    Assert::non_positive(&cube.signed_distance(&[0.5; 3].into()))?;
    Assert::non_negative(&cube.signed_distance(&[2.0; 3].into()))
}

#[test]
fn projection_normal_points_out_of_the_solid() -> Result<(), AssertionError> {
    let cube = cube_solid();
    [
        ([2.0, 0.5, 0.5], [1.0, 0.0, 0.0]),
        ([-1.0, 0.5, 0.5], [-1.0, 0.0, 0.0]),
        ([0.5, 2.0, 0.5], [0.0, 1.0, 0.0]),
        ([0.5, -1.0, 0.5], [0.0, -1.0, 0.0]),
        ([0.5, 0.5, 2.0], [0.0, 0.0, 1.0]),
        ([0.5, 0.5, 0.9], [0.0, 0.0, 1.0]),
        ([0.1, 0.5, 0.5], [-1.0, 0.0, 0.0]),
    ]
    .iter()
    .try_for_each(|&(point, normal)| {
        let projected = cube.project(&point.into()).unwrap().normal;
        Assert::default().eq_within_tols(&projected, &Direction::from(normal))
    })
}

fn grid(low: f64, high: f64, steps: usize) -> Vec<Coordinate<3>> {
    let at = |index: usize| low + (high - low) * (index as f64 + 0.37) / steps as f64;
    (0..steps)
        .flat_map(|i| (0..steps).flat_map(move |j| (0..steps).map(move |k| (i, j, k))))
        .map(|(i, j, k)| [at(i), at(j), at(k)].into())
        .collect()
}

fn inside_agrees_with(
    solid: &Watertight,
    points: &[Coordinate<3>],
    known: impl Fn(&Coordinate<3>) -> Option<bool>,
) {
    let decided: Vec<(bool, bool)> = points
        .iter()
        .filter_map(|point| known(point).map(|expected| (solid.inside(point), expected)))
        .collect();
    assert!(decided.len() > points.len() / 2);
    assert!(decided.iter().any(|&(_, expected)| expected));
    assert!(decided.iter().any(|&(_, expected)| !expected));
    assert!(decided.iter().all(|&(inside, expected)| inside == expected));
}

#[test]
fn a_point_is_inside_a_cube_where_the_box_distance_is_negative() {
    inside_agrees_with(&cube_solid(), &grid(-0.5, 1.5, 12), |point| {
        let distance = box_distance([point[0].value(), point[1].value(), point[2].value()]);
        Some(distance < Quantity::default())
    });
}

#[test]
fn a_point_is_inside_a_sphere_where_its_radius_is_less_than_that_of_the_sphere() {
    let sphere = Watertight::try_from(sphere(8, 16, 1.0)).unwrap();
    inside_agrees_with(&sphere, &grid(-1.3, 1.3, 12), |point| {
        let radius = point.norm().value();
        (!(0.9..=1.01).contains(&radius)).then_some(radius < 1.0)
    });
}

const RESOLUTION: f64 = 1e-6;

fn crossings(solid: &Watertight, center: f64, reach: f64) {
    let mut random = Lcg(11);
    let mut point = |scale: f64| -> Coordinate<3> {
        [0, 1, 2]
            .map(|_| center + scale * (2.0 * random.unit() - 1.0))
            .into()
    };
    let pairs: Vec<(Coordinate<3>, Coordinate<3>)> = (0..400)
        .map(|_| (point(0.3 * reach), point(2.0 * reach)))
        .filter(|(inside, outside)| solid.inside(inside) && !solid.inside(outside))
        .collect();
    assert!(pairs.len() > 100);
    pairs.iter().for_each(|(inside, outside)| {
        let resolution = Length::meters(RESOLUTION);
        let crossing = solid.crossing(inside, outside, resolution);
        let (along, whole) = (&crossing - inside, outside - inside);
        let fraction = (&along * &whole) / whole.norm_squared();
        assert!((0.0..=1.0).contains(&fraction.value()));
        assert!((&along - &whole * fraction).norm().value() < 1e-12);
        let on_surface = solid.project(&crossing).unwrap().point;
        assert!((&on_surface - &crossing).norm().value() < 1e-10);
        let halved = halved_crossing(solid, inside, outside, resolution);
        assert!((&crossing - &halved).norm() <= resolution * 2.0);
    });
}

#[test]
fn a_crossing_of_a_cube_is_on_the_segment_and_the_surface_where_halving_finds_it() {
    crossings(&cube_solid(), 0.5, 0.5);
}

#[test]
fn a_crossing_of_a_sphere_is_on_the_segment_and_the_surface_where_halving_finds_it() {
    crossings(&Watertight::try_from(sphere(8, 16, 1.0)).unwrap(), 0.0, 1.0);
}

#[test]
fn a_crossing_is_found_exactly_by_the_ray_not_to_the_resolution() {
    let crossing = cube_solid().crossing(
        &[0.5; 3].into(),
        &[2.0, 0.5, 0.5].into(),
        Length::meters(1e-3),
    );
    assert!((&crossing - &[1.0, 0.5, 0.5].into()).norm().value() < 1e-14);
}

#[test]
fn a_crossing_is_halved_when_the_surface_is_not_between_the_points() {
    let cube = cube_solid();
    let (inside, other) = ([0.5; 3].into(), [0.9, 0.5, 0.5].into());
    let resolution = Length::meters(1e-3);
    assert_eq!(
        cube.crossing(&inside, &other, resolution),
        halved_crossing(&cube, &inside, &other, resolution)
    );
}

#[test]
fn the_crossing_of_a_solid_that_does_not_say_is_found_by_halving_to_the_resolution() {
    let ball = crate::geometry::csg::Sphere::new([0.0; 3].into(), Length::meters(2.0)).unwrap();
    let crossing = ball.crossing(
        &[0.1, 0.0, 0.0].into(),
        &[5.0, 0.0, 0.0].into(),
        Length::meters(1e-9),
    );
    assert!((crossing.norm().value() - 2.0).abs() < 2e-9);
}

fn is_sync<T: Sync>() {}

#[test]
fn a_surface_and_a_solid_made_from_it_are_shared_between_threads() {
    is_sync::<Tessellation>();
    is_sync::<Watertight>();
}

fn answers(solid: &Watertight, points: &[Coordinate<3>]) -> Vec<(bool, Option<Coordinate<3>>)> {
    let center: Coordinate<3> = [0.1, 0.0, 0.0].into();
    points
        .iter()
        .map(|point| {
            let inside = solid.inside(point);
            let crossing = (!inside).then(|| solid.crossing(&center, point, Length::meters(1e-9)));
            (inside, crossing)
        })
        .collect()
}

#[test]
fn a_solid_asked_from_several_threads_at_once_as_it_is_built_answers_as_it_does_alone() {
    let points = grid(-1.3, 1.3, 14);
    let alone = answers(&Watertight::try_from(sphere(8, 16, 1.0)).unwrap(), &points);
    assert!(alone.iter().any(|(inside, _)| *inside) && alone.iter().any(|(inside, _)| !inside));
    let shared = Watertight::try_from(sphere(8, 16, 1.0)).unwrap();
    let start = Barrier::new(4);
    let together: Vec<_> = scope(|scope| {
        let threads: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    answers(&shared, &points)
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect()
    });
    together
        .iter()
        .for_each(|answered| assert_eq!(answered, &alone));
}

#[test]
fn the_curvature_of_a_watertight_sphere_is_found_from_its_nodes_and_is_the_reciprocal_of_the_radius()
-> Result<(), AssertionError> {
    let radius = 2.0;
    let ball = Watertight::try_from(sphere(24, 48, radius))?;
    for point in grid(-1.3 * radius, 1.3 * radius, 7)
        .iter()
        .filter(|point| point.norm().value() > 0.5)
    {
        let curvature = ball.curvature(point).ok_or("a surface knows it")?.value();
        assert!((curvature * radius - 1.0).abs() < 0.1, "{curvature}");
    }
    Ok(())
}

#[test]
fn the_curvature_of_a_watertight_cube_is_zero_where_it_is_flat_and_known_at_its_creases()
-> Result<(), AssertionError> {
    let cube = cube_solid();
    for point in grid(-0.2, 1.2, 5) {
        let curvature = cube.curvature(&point).ok_or("a surface knows it")?.value();
        assert!(curvature.is_finite() && curvature >= 0.0);
    }
    let middle = cube.curvature(&[0.5, 0.5, -0.3].into());
    assert_eq!(middle.ok_or("a surface knows it")?.value(), 0.0);
    Ok(())
}

#[test]
fn the_curvature_at_a_node_of_a_watertight_surface_is_that_found_for_the_node()
-> Result<(), AssertionError> {
    let solid = Watertight::try_from(sphere(10, 20, 1.5))?;
    let curvatures = solid.curvatures().to_vec();
    assert!(curvatures.windows(2).any(|pair| pair[0] != pair[1]));
    for (node, point) in solid.mesh().coordinates().iter().enumerate() {
        let found = solid.curvature(point).ok_or("a surface knows it")?.value();
        assert!((found - curvatures[node]).abs() <= 1e-9 * (1.0 + curvatures[node]));
    }
    Ok(())
}
