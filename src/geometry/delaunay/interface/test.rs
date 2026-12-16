use super::super::{
    Delaunay, DelaunayError,
    test::{CELLS, check, coordinates, determinant, floats, lattice},
};
use crate::math::assert::AssertionError;
use crate::{
    geometry::{
        mesh::{Connectivity, Mesh, Verdict},
        predicates::test::Lcg,
    },
    math::Tensor,
};
use core::array::from_fn;

macro_rules! public {
    ($name:ident, $dimension:literal, $block:ident) => {
        #[test]
        fn $name() -> Result<(), AssertionError> {
            let (lattice, _) = lattice::<$dimension>();
            let delaunay = Delaunay::try_from(coordinates(&floats(&lattice)))?;
            let quarters: Vec<[i64; $dimension]> =
                lattice.iter().map(|point| point.map(|x| 4 * x)).collect();
            let mut random = Lcg(16);
            (0..2000).for_each(|_| {
                let query: [i64; $dimension] =
                    from_fn(|_| (random.bits() % (6 * CELLS as u64 + 1)) as i64 - 4);
                let found = delaunay.locate(&query.map(|x| x as f64 / 4.0).into());
                assert_eq!(
                    found.is_some(),
                    query.iter().all(|x| (0..=4 * CELLS).contains(x))
                );
                if let Some(element) = found {
                    let nodes = delaunay.element(element);
                    let corners = nodes.map(|node| quarters[node]);
                    let sign = determinant(&corners).signum();
                    (0..nodes.len()).for_each(|slot| {
                        let mut moved = corners;
                        moved[slot] = query;
                        assert!(determinant(&moved) * sign >= 0)
                    })
                }
            });
            assert_eq!(delaunay.locate(&[f64::NAN; $dimension].into()), None);
            let elements: Vec<_> = (0..delaunay.number_of_elements())
                .map(|element| delaunay.element(element))
                .collect();
            let mesh = Mesh::from(delaunay);
            let [Connectivity::$block(block)] = mesh.iter().collect::<Vec<_>>()[..] else {
                panic!("not one block of the expected kind")
            };
            assert!(block.iter().eq(elements.iter()));
            assert!(
                mesh.minimum_jacobians()
                    .iter()
                    .flatten()
                    .all(|&jacobian| jacobian > 0.0)
            );
            assert_eq!(mesh.coordinates().len(), lattice.len());
            Ok(())
        }
    };
}

public!(
    a_triangulation_in_the_plane_is_used_and_turned_into_a_mesh,
    2,
    Triangular
);
public!(
    a_triangulation_in_space_is_used_and_turned_into_a_mesh,
    3,
    Tetrahedral
);

macro_rules! insertion {
    ($name:ident, $dimension:literal) => {
        #[test]
        fn $name() -> Result<(), AssertionError> {
            let simplices = |delaunay: &Delaunay<$dimension>| {
                let mut simplices: Vec<Vec<usize>> = (0..delaunay.number_of_elements())
                    .map(|element| {
                        let mut nodes = delaunay.element(element).to_vec();
                        nodes.sort_unstable();
                        nodes
                    })
                    .collect();
                simplices.sort_unstable();
                simplices
            };
            let mut random = Lcg(7);
            let (lattice, _) = lattice::<$dimension>();
            let mut scattered: Vec<[f64; $dimension]> = (0..300)
                .map(|_| from_fn(|_| (random.bits() % 9) as f64 / 8.0))
                .collect();
            scattered.extend((0..300).map(|_| -> [f64; $dimension] { from_fn(|_| random.unit()) }));
            let mut distinct: Vec<[f64; $dimension]> = Vec::new();
            scattered.into_iter().for_each(|point| {
                if !distinct.contains(&point) {
                    distinct.push(point)
                }
            });
            let scattered = distinct;
            for points in [floats(&lattice), scattered].into_iter() {
                let all = Delaunay::try_from(coordinates(&points))?;
                let start = points.len() / 3;
                let mut delaunay = Delaunay::try_from(coordinates(&points[..start]))?;
                (start..points.len()).for_each(|node| {
                    assert_eq!(delaunay.insert(points[node].into()), Ok(node));
                    assert_eq!(delaunay.points().len(), node + 1)
                });
                assert_eq!(simplices(&delaunay), simplices(&all));
                assert_eq!(delaunay.number_of_elements(), all.number_of_elements());
                check(&delaunay)?;
            }

            Ok(())
        }
    };
}

insertion!(
    points_inserted_one_at_a_time_give_the_triangulation_of_them_all_in_the_plane,
    2
);
insertion!(
    points_inserted_one_at_a_time_give_the_triangulation_of_them_all_in_space,
    3
);

#[test]
fn an_inserted_point_outside_the_hull_enlarges_it_and_is_found() -> Result<(), AssertionError> {
    let mut delaunay = Delaunay::try_from(coordinates(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]))?;
    let outside = [1.0, 1.0, 1.0];
    assert_eq!(delaunay.locate(&outside.into()), None);
    assert_eq!(delaunay.insert(outside.into()), Ok(4));
    assert!(delaunay.number_of_elements() > 1);
    assert!(delaunay.locate(&outside.into()).is_some());
    assert!(delaunay.locate(&[0.3, 0.3, 0.3].into()).is_some());
    Ok(())
}

#[test]
fn a_point_that_is_not_finite_or_equals_another_is_not_inserted() -> Result<(), AssertionError> {
    let mut delaunay = Delaunay::try_from(coordinates(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))?;
    assert_eq!(
        delaunay.insert([f64::NAN, 0.0].into()),
        Err(DelaunayError::NonFinite(3))
    );
    assert_eq!(
        delaunay.insert([1.0, 0.0].into()),
        Err(DelaunayError::Duplicate([1, 3]))
    );
    assert_eq!(
        (delaunay.points().len(), delaunay.number_of_elements()),
        (3, 1)
    );
    assert_eq!(delaunay.insert([1.0, 1.0].into()), Ok(3));
    Ok(())
}
