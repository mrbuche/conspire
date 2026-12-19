use super::*;
use crate::{
    constitutive::solid::{PlaneStrain, hyperelastic::NeoHookean},
    fem::{
        block::Block,
        element::{
            linear::Hexahedron, planar::Quadrilateral, solid::averaged::jacobian::VolumeAverage,
        },
        model::thickness::ThicknessElements,
        solid::loads::NodalAreas,
    },
    geometry::{
        Coordinates,
        mesh::{Connectivity, Mesh, NodeSet, SideSet},
    },
    math::{
        Scalar,
        assert::{Assert, AssertionError},
    },
    units::{Length, Stress},
};

type Hex = Block<NeoHookean, Hexahedron, 8, 3, 8, 8>;
type Quad = Block<PlaneStrain<NeoHookean>, Quadrilateral, 4, 2, 4, 4>;

fn neo_hookean() -> NeoHookean {
    NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    }
}

fn material() -> PlaneStrain<NeoHookean> {
    PlaneStrain(neo_hookean())
}

fn hexahedra() -> Result<Model<Hex, 3>, AssertionError> {
    let nodes = (0..2)
        .flat_map(|k| {
            (0..2).flat_map(move |j| (0..3).map(move |i| [i as Scalar, j as Scalar, k as Scalar]))
        })
        .collect::<Vec<_>>();
    let mut mesh = Mesh::from((
        vec![Connectivity::Hexahedral(
            vec![[0, 1, 4, 3, 6, 7, 10, 9], [1, 2, 5, 4, 7, 8, 11, 10]].into(),
        )],
        nodes.into(),
    ));
    mesh.set_node_sets(vec![NodeSet::new(vec![0, 1, 2]).with_name("bottom")].into());
    mesh.set_side_sets(vec![SideSet::new(vec![(0, 4), (1, 4)])].into());
    Model::try_from((mesh, neo_hookean())).map_err(|message| AssertionError { message })
}

fn coordinates() -> Coordinates<2> {
    (0..3)
        .flat_map(|j| (0..3).map(move |i| [i as Scalar, j as Scalar]))
        .collect::<Vec<_>>()
        .into()
}

fn quadrilaterals(cells: &[usize]) -> Connectivity {
    Connectivity::Quadrilateral(
        cells
            .iter()
            .map(|&a| [a, a + 1, a + 4, a + 3])
            .collect::<Vec<_>>()
            .into(),
    )
}

fn right(mut mesh: Mesh<2>) -> Mesh<2> {
    mesh.set_side_sets(vec![SideSet::new(vec![(1, 1), (3, 1)])].into());
    mesh
}

#[test]
fn a_model_in_space_has_the_same_nodes_and_sides_with_its_jacobians_averaged()
-> Result<(), AssertionError> {
    let model = hexahedra()?;
    let coordinates = model.coordinates.clone();
    let side_set = model.side_sets().iter().next().unwrap().clone();
    let side_sets = model.side_sets().clone();
    let node_sets = model.node_sets().clone();
    let areas = model.nodal_areas(&side_set);
    let averaged = model.with_averaged_jacobian(VolumeAverage);
    assert_eq!(averaged.side_sets(), &side_sets);
    assert_eq!(averaged.node_sets(), &node_sets);
    assert_eq!(node_sets.iter().count(), 1);
    Assert::eq(&averaged.coordinates, &coordinates)?;
    assert_eq!(averaged.nodal_areas(&side_set), areas);
    Ok(())
}

#[test]
fn a_model_in_the_plane_keeps_the_thickness_of_its_elements() -> Result<(), AssertionError> {
    let model = Model::<Quad, 2>::try_from((
        right(Mesh::from((
            vec![quadrilaterals(&[0, 1, 3, 4])],
            coordinates(),
        ))),
        (material(), Length::meters(0.3)),
    ))
    .map_err(|message| AssertionError { message })?;
    let side_set = model.side_sets().iter().next().unwrap().clone();
    let areas = model.nodal_areas(&side_set);
    let averaged = model.with_averaged_jacobian(VolumeAverage);
    assert!(areas.is_ok());
    assert_eq!(averaged.nodal_areas(&side_set), areas);
    Ok(())
}

#[test]
fn the_blocks_of_a_model_each_keep_their_thickness_and_the_numbering_through_them()
-> Result<(), AssertionError> {
    let model = Model::<Blocks<Quad, Quad>, 2>::try_from((
        right(Mesh::from((
            vec![quadrilaterals(&[0, 1]), quadrilaterals(&[3, 4])],
            coordinates(),
        ))),
        (
            (material(), Length::meters(0.3)),
            (material(), Length::meters(0.5)),
        ),
    ))
    .map_err(|message| AssertionError { message })?;
    let side_set = model.side_sets().iter().next().unwrap().clone();
    let areas = model.nodal_areas(&side_set);
    let thicknesses = (0..4)
        .map(|element| model.thickness_of_element(element))
        .collect::<Vec<_>>();
    let elements = model.number_of_elements();
    let averaged = model.with_averaged_jacobian(VolumeAverage);
    assert_eq!(averaged.number_of_elements(), elements);
    assert_eq!(
        (0..4)
            .map(|element| averaged.thickness_of_element(element))
            .collect::<Vec<_>>(),
        thicknesses
    );
    assert_eq!(averaged.nodal_areas(&side_set), areas);
    assert_eq!(thicknesses[0], Some(Length::meters(0.3)));
    assert_eq!(thicknesses[3], Some(Length::meters(0.5)));
    Ok(())
}
