use super::super::{
    Delaunay,
    test::{CELLS, coordinates, determinant, floats, lattice},
};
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
        fn $name() {
            let (lattice, _) = lattice::<$dimension>();
            let delaunay = Delaunay::try_from(coordinates(&floats(&lattice))).unwrap();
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
