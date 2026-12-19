use crate::{
    constitutive::solid::{PlaneStrain, hyperelastic::NeoHookean},
    fem::{
        Blocks, Model, block::Block, element::planar::Quadrilateral,
        model::thickness::ThicknessElements,
    },
    geometry::{
        Coordinates,
        mesh::{Connectivity, Mesh, SideSet, SideSets},
    },
    math::{
        Quantity, Scalar,
        assert::{Assert, AssertionError},
    },
    units::{Area, Length, Stress},
};

type Quad = Block<PlaneStrain<NeoHookean>, Quadrilateral, 4, 2, 4, 4>;

fn material() -> PlaneStrain<NeoHookean> {
    PlaneStrain(NeoHookean {
        bulk_modulus: Stress::pascals(13.0),
        shear_modulus: Stress::pascals(3.0),
    })
}

fn thickness(meters: Scalar) -> Quantity<Length> {
    Length::meters(meters)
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

fn the_areas_are(
    areas: Result<Vec<Quantity<Area>>, String>,
    expected: &[Scalar],
) -> Result<(), AssertionError> {
    let areas = areas.map_err(|message| AssertionError { message })?;
    assert_eq!(areas.len(), expected.len());
    areas
        .iter()
        .zip(expected)
        .try_for_each(|(area, &expected)| {
            Assert::default().eq_within_tols(area, &Area::square_meters(expected))
        })
}

#[test]
fn a_side_has_half_of_its_length_times_the_thickness_at_each_node() -> Result<(), AssertionError> {
    let model = Model::<Quad, 2>::try_from((
        right(Mesh::from((
            vec![quadrilaterals(&[0, 1, 3, 4])],
            coordinates(),
        ))),
        (material(), thickness(0.3)),
    ))
    .map_err(|message| AssertionError { message })?;
    let side_set = model.side_sets().iter().next().unwrap().clone();
    the_areas_are(
        model.nodal_areas(&side_set),
        &[0.0, 0.0, 0.15, 0.0, 0.0, 0.3, 0.0, 0.0, 0.15],
    )
}

#[test]
fn a_side_has_the_thickness_of_the_block_that_its_element_is_in() -> Result<(), AssertionError> {
    let model = Model::<Blocks<Quad, Quad>, 2>::try_from((
        right(Mesh::from((
            vec![quadrilaterals(&[0, 1]), quadrilaterals(&[3, 4])],
            coordinates(),
        ))),
        ((material(), thickness(0.3)), (material(), thickness(0.5))),
    ))
    .map_err(|message| AssertionError { message })?;
    let side_set = model.side_sets().iter().next().unwrap().clone();
    the_areas_are(
        model.nodal_areas(&side_set),
        &[0.0, 0.0, 0.15, 0.0, 0.0, 0.4, 0.0, 0.0, 0.25],
    )
}

#[test]
fn the_elements_are_numbered_through_the_blocks() -> Result<(), AssertionError> {
    let model = Model::<Blocks<Quad, Quad>, 2>::try_from((
        Mesh::from((
            vec![quadrilaterals(&[0]), quadrilaterals(&[1, 3, 4])],
            coordinates(),
        )),
        ((material(), thickness(0.3)), (material(), thickness(0.5))),
    ))
    .map_err(|message| AssertionError { message })?;
    assert_eq!(model.number_of_elements(), 4);
    assert_eq!(model.thickness_of_element(0), Some(thickness(0.3)));
    assert_eq!(model.thickness_of_element(1), Some(thickness(0.5)));
    assert_eq!(model.thickness_of_element(3), Some(thickness(0.5)));
    assert_eq!(model.thickness_of_element(4), None);
    Ok(())
}

#[test]
fn a_side_set_that_is_not_on_the_mesh_has_no_areas() -> Result<(), AssertionError> {
    let mut mesh = Mesh::from((vec![quadrilaterals(&[0, 1, 3, 4])], coordinates()));
    mesh.set_side_sets(SideSets::from(vec![SideSet::new(vec![(9, 1)])]));
    let model = Model::<Quad, 2>::try_from((mesh, (material(), thickness(0.3))))
        .map_err(|message| AssertionError { message })?;
    let side_set = model.side_sets().iter().next().unwrap().clone();
    assert!(model.nodal_areas(&side_set).is_err());
    Ok(())
}
