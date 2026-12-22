use super::{ShapeGradient, Simplex};
use crate::{
    geometry::{
        Coordinate, Coordinates,
        mesh::{Connectivity, Mesh},
    },
    math::{
        Reference, TensorRank1,
        assert::{Assert, AssertionError},
    },
};
use core::array::from_fn;

fn within() -> Assert {
    Assert {
        abs_tol: 1e-12,
        rel_tol: 1e-12,
        ..Default::default()
    }
}

fn close(a: f64, b: f64) -> Result<(), AssertionError> {
    within().eq_within_tols(a, &b)
}

fn simplex<const D: usize, const N: usize>(points: [[f64; D]; N]) -> Simplex<D, N> {
    Simplex::new(from_fn(|node| node), points.map(Coordinate::from))
}

fn close_gradients<const D: usize, const N: usize>(
    simplex: &Simplex<D, N>,
    expected: [[f64; D]; N],
) -> Result<(), AssertionError> {
    simplex
        .gradients
        .iter()
        .zip(expected)
        .try_for_each(|(gradient, row)| {
            within().eq_within_tols(gradient, &ShapeGradient::from(row))
        })
}

fn gradient_of<const D: usize, const N: usize>(
    simplex: &Simplex<D, N>,
    values: [f64; N],
) -> ShapeGradient<D> {
    simplex
        .gradients
        .iter()
        .zip(values)
        .map(|(gradient, value)| gradient * value)
        .sum()
}

#[test]
fn unit_triangle() -> Result<(), AssertionError> {
    let s = simplex([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
    close(s.volume, 0.5)?;
    close_gradients(&s, [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
}

#[test]
fn unit_tetrahedron() -> Result<(), AssertionError> {
    let s = simplex([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]);
    close(s.volume, 1.0 / 6.0)?;
    close_gradients(
        &s,
        [
            [-1.0, -1.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )
}

#[test]
fn triangle_embedded_in_space() -> Result<(), AssertionError> {
    let (c, s) = (0.7f64.cos(), 0.7f64.sin());
    let place = |x: f64, y: f64| [x + 3.0, c * y - 1.0, s * y + 2.0];
    let points = [place(0.0, 0.0), place(2.0, 0.0), place(0.0, 3.0)];
    let triangle = simplex(points);
    close(triangle.volume, 3.0)?;
    let full = ShapeGradient::<3>::from([2.0, -1.0, 0.5]);
    let field = |p: [f64; 3]| (&full * &Coordinate::from(p)).value();
    let gradient = gradient_of(&triangle, points.map(field));
    let normal = TensorRank1::<3, Reference>::from([0.0, -s, c]);
    let in_plane = &full - &normal * (&full * &normal);
    within().eq_within_tols(&gradient, &in_plane)
}

#[test]
fn gradients_sum_to_zero_and_reproduce_linear_fields() -> Result<(), AssertionError> {
    let points = [
        [0.1, 0.2, 0.0],
        [1.3, 0.1, 0.4],
        [0.4, 1.5, 0.2],
        [0.3, 0.4, 1.7],
    ];
    let tetrahedron = simplex(points);
    let constant = gradient_of(&tetrahedron, [1.0; 4]);
    within().eq_within_tols(&constant, &ShapeGradient::from([0.0; 3]))?;
    let slope = ShapeGradient::<3>::from([1.5, -2.0, 0.25]);
    let gradient = gradient_of(
        &tetrahedron,
        points.map(|p| (&slope * &Coordinate::from(p)).value()),
    );
    within().eq_within_tols(&gradient, &slope)
}

fn mesh() -> Mesh<2> {
    (
        vec![
            Connectivity::Triangular(vec![[0usize, 1, 2]].into()),
            Connectivity::Triangular(vec![[1usize, 3, 2]].into()),
        ],
        Coordinates::from([
            Coordinate::from([0.0, 0.0]),
            Coordinate::from([1.0, 0.0]),
            Coordinate::from([0.0, 1.0]),
            Coordinate::from([1.0, 1.0]),
        ]),
    )
        .into()
}

#[test]
fn simplices_over_a_subset_of_elements() -> Result<(), AssertionError> {
    let mesh = mesh();
    let all = mesh.simplices_over::<3>(&[0, 1]).unwrap();
    assert_eq!(all.len(), 2);
    assert_eq!(all[1].nodes, [1, 3, 2]);
    let second = mesh.simplices_over::<3>(&[1]).unwrap();
    assert_eq!(second.len(), 1);
    assert!(mesh.simplices_over::<3>(&[]).unwrap().is_empty());
    close(second[0].volume, 0.5)
}

#[test]
fn the_node_count_must_match_the_elements() -> Result<(), AssertionError> {
    assert!(mesh().simplices_over::<4>(&[0]).is_none());
    let tetrahedron = Mesh::from((
        vec![Connectivity::Tetrahedral(vec![[0usize, 1, 2, 3]].into())],
        Coordinates::from([
            Coordinate::from([0.0, 0.0, 0.0]),
            Coordinate::from([1.0, 0.0, 0.0]),
            Coordinate::from([0.0, 1.0, 0.0]),
            Coordinate::from([0.0, 0.0, 1.0]),
        ]),
    ));
    assert!(tetrahedron.simplices_over::<3>(&[0]).is_none());
    close(
        tetrahedron.simplices_over::<4>(&[0]).unwrap()[0].volume,
        1.0 / 6.0,
    )
}

#[test]
fn non_simplicial_meshes_have_no_simplices() {
    let quadrilateral = Mesh::from((
        vec![Connectivity::Quadrilateral(vec![[0usize, 1, 2, 3]].into())],
        Coordinates::from([
            Coordinate::from([0.0, 0.0]),
            Coordinate::from([1.0, 0.0]),
            Coordinate::from([1.0, 1.0]),
            Coordinate::from([0.0, 1.0]),
        ]),
    ));
    assert!(quadrilateral.simplices_over::<4>(&[0]).is_none());
}
