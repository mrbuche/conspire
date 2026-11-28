use crate::geometry::{
    Coordinates,
    mesh::{Connectivity, Mesh},
};

fn mesh(connectivity: Vec<[usize; 3]>, points: Vec<[f64; 3]>) -> Mesh<3> {
    Mesh::from((
        vec![Connectivity::Triangular(connectivity.into())],
        Coordinates::from(points),
    ))
}

fn beside_the_corner(second: [usize; 3], points: [[f64; 3]; 3]) -> Vec<[usize; 2]> {
    let corner = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
    mesh(
        vec![[0, 1, 2], second],
        corner.into_iter().chain(points).collect(),
    )
    .self_intersections()
}

#[test]
fn a_vertex_touching_the_inside_of_a_face_intersects_it() {
    let points = [[0.5, 0.5, 0.0], [0.5, 0.5, 1.0], [1.0, 0.5, 1.0]];
    assert_eq!(beside_the_corner([3, 4, 5], points), vec![[0, 1]]);
}

#[test]
fn a_vertex_touching_an_edge_intersects_it() {
    let points = [[1.0, 0.0, 0.0], [1.0, -1.0, 1.0], [2.0, -1.0, 1.0]];
    assert_eq!(beside_the_corner([3, 4, 5], points), vec![[0, 1]]);
}

#[test]
fn vertices_at_one_point_without_a_shared_node_intersect() {
    let points = [[0.0, 0.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]];
    assert_eq!(beside_the_corner([3, 4, 5], points), vec![[0, 1]]);
}

#[test]
fn edges_running_along_each_other_without_shared_nodes_intersect() {
    let points = [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [1.0, -1.0, 0.0]];
    assert_eq!(beside_the_corner([3, 4, 5], points), vec![[0, 1]]);
}

#[test]
fn edges_crossing_at_a_point_intersect() {
    let points = [[1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [1.0, -1.0, 1.0]];
    assert_eq!(beside_the_corner([3, 4, 5], points), vec![[0, 1]]);
}

#[test]
fn a_vertex_touching_the_edge_of_a_neighbor_intersects_it() {
    let points = [[1.0, 0.0, 0.0], [-1.0, -1.0, 1.0], [0.0, 0.0, 0.0]];
    assert_eq!(beside_the_corner([0, 3, 4], points), vec![[0, 1]]);
}

#[test]
fn a_neighbor_leaving_a_shared_node_does_not_intersect() {
    let points = [[-1.0, 0.0, 1.0], [0.0, -1.0, 1.0], [0.0, 0.0, 0.0]];
    assert!(beside_the_corner([0, 3, 4], points).is_empty());
}

#[test]
fn a_neighbor_with_vertices_on_both_sides_beyond_a_shared_node_does_not_intersect() {
    let points = [[-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [0.0, 0.0, 0.0]];
    assert!(beside_the_corner([0, 3, 4], points).is_empty());
}

#[test]
fn a_face_on_top_of_its_neighbor_through_a_doubled_node_intersects_it() {
    let points = [[0.0, 2.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 1.0]];
    assert_eq!(beside_the_corner([1, 0, 3], points), vec![[0, 1]]);
}

#[test]
fn a_closed_tetrahedron_does_not_intersect_itself() {
    let mesh = mesh(
        vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    );
    assert!(mesh.self_intersections().is_empty());
}

#[test]
fn a_face_with_no_area_is_degenerate_and_not_paired() {
    let mesh = mesh(
        vec![[0, 1, 2], [0, 1, 3]],
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
    );
    assert_eq!(mesh.degenerate_faces(), vec![1]);
    assert!(mesh.self_intersections().is_empty());
}

#[test]
fn piercing_triangles_intersect() {
    let mesh = mesh(
        vec![[0, 1, 2], [3, 4, 5]],
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.5, 0.5, -1.0],
            [0.5, 0.5, 1.0],
            [1.0, 1.0, 0.0],
        ],
    );
    assert_eq!(mesh.self_intersections(), vec![[0, 1]]);
}

#[test]
fn separated_triangles_do_not_intersect() {
    let mesh = mesh(
        vec![[0, 1, 2], [3, 4, 5]],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 5.0],
            [1.0, 0.0, 5.0],
            [0.0, 1.0, 5.0],
        ],
    );
    assert!(mesh.self_intersections().is_empty());
}

#[test]
fn coplanar_triangles_that_overlap_intersect() {
    let mesh = mesh(
        vec![[0, 1, 2], [3, 4, 5]],
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.5, 0.5, 0.0],
            [2.5, 0.5, 0.0],
            [0.5, 2.5, 0.0],
        ],
    );
    assert_eq!(mesh.self_intersections(), vec![[0, 1]]);
}

#[test]
fn a_coplanar_triangle_inside_another_intersects_it() {
    let mesh = mesh(
        vec![[0, 1, 2], [3, 4, 5]],
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.2, 0.2, 0.0],
            [0.8, 0.2, 0.0],
            [0.2, 0.8, 0.0],
        ],
    );
    assert_eq!(mesh.self_intersections(), vec![[0, 1]]);
}

#[test]
fn nearly_coplanar_triangles_that_cross_intersect() {
    let mesh = mesh(
        vec![[0, 1, 2], [3, 4, 5]],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.1, -1.0e-9],
            [0.6, 0.1, 1.0e-9],
            [0.1, 0.6, 1.0e-9],
        ],
    );
    assert_eq!(mesh.self_intersections(), vec![[0, 1]]);
}

#[test]
fn a_triangle_crossing_another_from_a_shared_vertex_intersects_it() {
    let mesh = mesh(
        vec![[0, 1, 2], [0, 3, 4]],
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.5, 0.5, -1.0],
            [0.5, 0.5, 1.0],
        ],
    );
    assert_eq!(mesh.self_intersections(), vec![[0, 1]]);
}

#[test]
fn coplanar_triangles_overlapping_from_a_shared_vertex_intersect() {
    let mesh = mesh(
        vec![[0, 1, 2], [0, 3, 4]],
        vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 0.5, 0.0],
            [0.5, 2.0, 0.0],
        ],
    );
    assert_eq!(mesh.self_intersections(), vec![[0, 1]]);
}

#[test]
fn triangles_folded_flat_over_a_shared_edge_intersect() {
    let mesh = mesh(
        vec![[0, 1, 2], [1, 0, 3]],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ],
    );
    assert_eq!(mesh.self_intersections(), vec![[0, 1]]);
}

#[test]
fn flat_neighbors_across_a_shared_edge_are_not_self_intersections() {
    let mesh = mesh(
        vec![[0, 1, 2], [1, 0, 3]],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
    );
    assert!(mesh.self_intersections().is_empty());
}

#[test]
fn flat_neighbors_at_a_shared_vertex_are_not_self_intersections() {
    let mesh = mesh(
        vec![[0, 1, 2], [0, 3, 4]],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
    );
    assert!(mesh.self_intersections().is_empty());
}

#[test]
fn coplanar_triangles_apart_do_not_intersect() {
    let mesh = mesh(
        vec![[0, 1, 2], [3, 4, 5]],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
    );
    assert!(mesh.self_intersections().is_empty());
}

#[test]
fn adjacent_triangles_are_not_self_intersections() {
    let mesh = mesh(
        vec![[0, 1, 2], [0, 1, 3]],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.5],
        ],
    );
    assert!(mesh.self_intersections().is_empty());
}
