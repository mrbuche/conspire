use super::{
    super::super::{
        Constraints,
        test::{bent, delaunay, schonhardt, tetrahedron, torus},
    },
    Edges, Piece,
};
use crate::math::assert::AssertionError;

#[test]
fn the_pieces_that_are_missing_are_those_that_no_tetrahedron_has() -> Result<(), AssertionError> {
    let mut missing = 0;
    for solid in [tetrahedron(), bent(), schonhardt(), torus(7, 4)] {
        let delaunay = delaunay(&solid)?;
        let constraints = Constraints::of(solid.faces(), solid.mesh().coordinates());
        let pieces = constraints
            .segments
            .iter()
            .map(|&segment| Piece {
                ends: segment,
                segment,
            })
            .collect::<Vec<_>>();
        let expected = (0..pieces.len())
            .filter(|&index| {
                let [a, b] = pieces[index].ends;
                !(0..delaunay.number_of_elements()).any(|element| {
                    let nodes = delaunay.element(element);
                    nodes.contains(&a) && nodes.contains(&b)
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(Edges::new(&delaunay, &pieces).missing(), expected);
        missing += expected.len();
    }
    assert!(missing > 0);
    Ok(())
}
