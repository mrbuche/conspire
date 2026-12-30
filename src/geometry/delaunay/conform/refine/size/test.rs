use super::super::test::{SETTINGS, ball, prepared, rough};
use crate::{
    geometry::{
        Coordinate,
        delaunay::conform::test::{bent, schonhardt, slit, torus},
        mesh::{Watertight, test::solid},
    },
    math::{Tensor, assert::AssertionError},
    units::Length,
};
use alloc::collections::BTreeSet;

fn solids() -> Result<Vec<Watertight>, AssertionError> {
    Ok(vec![
        ball()?,
        rough()?,
        torus(16, 8),
        torus(24, 6),
        schonhardt(),
        bent(),
        torus(7, 4),
        slit(),
        solid([0.0; 3], [1.0, 2.0, 3.0]),
    ])
}

#[test]
fn the_size_at_a_node_is_the_mean_length_of_the_edges_of_walls_that_meet_there()
-> Result<(), AssertionError> {
    for solid in solids()? {
        let (delaunay, walls, sizes) = prepared(&solid)?;
        assert_eq!(sizes.len(), delaunay.points().len());
        let edges: BTreeSet<[usize; 2]> = walls
            .iter()
            .flat_map(|&[a, b, c]| [[a, b], [b, c], [a, c]])
            .collect();
        for (node, size) in sizes.iter().enumerate() {
            let lengths: Vec<f64> = edges
                .iter()
                .filter(|edge| edge.contains(&node))
                .map(|&[a, b]| {
                    (&delaunay.points()[a] - &delaunay.points()[b])
                        .norm()
                        .value()
                })
                .collect();
            let mean = lengths.iter().sum::<f64>() / lengths.len().max(1) as f64;
            assert!((size.value() - mean).abs() < 1e-12 * (1.0 + mean));
        }
    }
    Ok(())
}

#[test]
fn the_size_at_a_point_added_is_interpolated_where_it_is() -> Result<(), AssertionError> {
    let graded = |point: &Coordinate<3>| {
        Length::meters(0.2 + 0.1 * point[0].value() + 0.05 * point[1].value())
    };
    let (mut delaunay, walls, _) = prepared(&ball()?)?;
    let before = delaunay.points().len();
    let mut sizes: Vec<_> = delaunay.points().iter().map(graded).collect();
    let refined = delaunay.refine_inside(&walls, &mut sizes, SETTINGS);
    assert!(refined.added > 100, "{refined:?}");
    for (point, size) in delaunay.points().iter().zip(&sizes).skip(before) {
        assert!((size.value() - graded(point).value()).abs() < 1e-9);
    }
    Ok(())
}
