use super::{
    super::super::{
        Constraints,
        test::{bent, delaunay, tetrahedron, torus},
    },
    Crowding, Piece,
};
use crate::math::{Tensor, assert::AssertionError};

#[test]
fn the_pieces_that_are_bad_are_those_that_are_not_edges_or_have_a_node_in_their_spheres()
-> Result<(), AssertionError> {
    let mut bad = 0;
    for solid in [tetrahedron(), bent(), torus(7, 4)] {
        let delaunay = delaunay(&solid)?;
        let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
        let pieces: Vec<Piece> = constraints
            .segments
            .iter()
            .map(|&segment| Piece {
                ends: segment,
                segment,
            })
            .collect();
        let crowding = Crowding::new(&delaunay, &pieces);
        let expected: Vec<usize> = (0..pieces.len())
            .filter(|&index| {
                let [a, b] = pieces[index].ends;
                let around: Vec<usize> = (0..delaunay.number_of_elements())
                    .filter(|&element| {
                        let nodes = delaunay.element(element);
                        nodes.contains(&a) && nodes.contains(&b)
                    })
                    .collect();
                around.is_empty()
                    || around.iter().any(|&element| {
                        delaunay
                            .element(element)
                            .into_iter()
                            .filter(|&node| node != a && node != b)
                            .any(|apex| {
                                let from_a = &delaunay.points()[a] - &delaunay.points()[apex];
                                let from_b = &delaunay.points()[b] - &delaunay.points()[apex];
                                let length =
                                    (&delaunay.points()[a] - &delaunay.points()[b]).norm_squared();
                                from_a * from_b < length * -1e-12
                            })
                    })
            })
            .collect();
        assert_eq!(crowding.bad(), expected);
        bad += expected.len();
    }
    assert!(bad > 0);
    Ok(())
}
