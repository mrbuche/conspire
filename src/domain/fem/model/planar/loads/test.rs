use crate::{
    constitutive::solid::{PlaneStrain, hyperelastic::NeoHookean},
    fem::{
        Blocks, Model, NodalCoordinates,
        block::Block,
        boundary::{Field, LoadAt, LoadStiffnessAt, Loads, Solid},
        diffusion::{NodalFields, NodalForces},
        element::{linear::Hexahedron, planar::Quadrilateral},
        model::thickness::ThicknessElements,
        solid::{NodalForcesSolid, NodalStiffnessesSolid, loads::NodalAreas},
    },
    geometry::{
        Coordinates,
        mesh::{Connectivity, Mesh, SideSet, SideSets},
    },
    math::{
        Quantity, Scalar,
        assert::{Assert, AssertionError},
    },
    units::{Area, Force, Length, Power, Stress, Temperature, Time},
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

type Hex = Block<NeoHookean, Hexahedron, 8, 3, 8, 8>;

fn square_and_slab(thickness: Scalar) -> Result<(Model<Quad, 2>, Model<Hex, 3>), AssertionError> {
    let mut plane = Mesh::from((
        vec![Connectivity::Quadrilateral(vec![[0, 1, 2, 3]].into())],
        vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].into(),
    ));
    plane.set_side_sets(vec![SideSet::new(vec![(0, 1)])].into());
    let mut space = Mesh::from((
        vec![Connectivity::Hexahedral(
            vec![[0, 1, 2, 3, 4, 5, 6, 7]].into(),
        )],
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, thickness],
            [1.0, 0.0, thickness],
            [1.0, 1.0, thickness],
            [0.0, 1.0, thickness],
        ]
        .into(),
    ));
    space.set_side_sets(vec![SideSet::new(vec![(0, 1)])].into());
    Ok((
        Model::try_from((plane, (material(), Length::meters(thickness))))
            .map_err(|message| AssertionError { message })?,
        Model::try_from((
            space,
            NeoHookean {
                bulk_modulus: Stress::pascals(13.0),
                shear_modulus: Stress::pascals(3.0),
            },
        ))
        .map_err(|message| AssertionError { message })?,
    ))
}

#[test]
fn a_traction_on_a_side_is_the_traction_on_the_face_of_the_extruded_body()
-> Result<(), AssertionError> {
    let (plane, space) = square_and_slab(0.3)?;
    let (plane_side, space_side) = (
        plane.side_sets().iter().next().unwrap(),
        space.side_sets().iter().next().unwrap(),
    );
    let planar = Loads::<Solid<2>>::new()
        .traction(&plane, plane_side, &[2.0, 3.0].into())
        .map_err(|message| AssertionError { message })?;
    let extruded = Loads::<Solid<3>>::new()
        .traction(&space, space_side, &[2.0, 3.0, 0.0].into())
        .map_err(|message| AssertionError { message })?;
    let mut plane_residual = NodalForcesSolid::<2>::zero(4);
    let mut space_residual = NodalForcesSolid::<3>::zero(8);
    planar
        .subtract_at(
            Time::seconds(0.0),
            &plane.coordinates.clone().into(),
            &mut plane_residual,
        )
        .map_err(|message| AssertionError { message })?;
    extruded
        .subtract_at(
            Time::seconds(0.0),
            &space.coordinates.clone().into(),
            &mut space_residual,
        )
        .map_err(|message| AssertionError { message })?;
    (0..4).try_for_each(|node| {
        (0..2).try_for_each(|i| {
            Assert::default().eq_within_tols(
                plane_residual[node][i],
                &(space_residual[node][i] + space_residual[node + 4][i]),
            )
        })
    })
}

#[test]
fn a_traction_on_a_side_is_half_of_its_length_times_the_thickness_at_each_node()
-> Result<(), AssertionError> {
    let (plane, _) = square_and_slab(0.3)?;
    let loads = Loads::<Solid<2>>::new()
        .traction(
            &plane,
            plane.side_sets().iter().next().unwrap(),
            &[2.0, 3.0].into(),
        )
        .map_err(|message| AssertionError { message })?;
    let mut residual = NodalForcesSolid::<2>::zero(4);
    loads
        .subtract_at(
            Time::seconds(0.0),
            &plane.coordinates.clone().into(),
            &mut residual,
        )
        .map_err(|message| AssertionError { message })?;
    Assert::default().eq_within_tols(
        residual,
        NodalForcesSolid::<2>::from([[0.0; 2], [-0.3, -0.45], [-0.3, -0.45], [0.0; 2]]),
    )
}

fn moved(thickness: Scalar) -> (NodalCoordinates<2>, NodalCoordinates<3>) {
    let plane = [[0.0, 0.0], [1.1, 0.1], [1.0, 1.2], [-0.1, 1.0]];
    (
        plane.into(),
        plane
            .iter()
            .map(|&[x, y]| [x, y, 0.0])
            .chain(plane.iter().map(|&[x, y]| [x, y, thickness]))
            .collect::<Vec<_>>()
            .into(),
    )
}

#[test]
fn a_pressure_on_a_side_is_the_pressure_on_the_face_of_the_extruded_body()
-> Result<(), AssertionError> {
    let (plane, space) = square_and_slab(0.3)?;
    let (x_plane, x_space) = moved(0.3);
    let planar = Loads::<Solid<2>>::new()
        .pressure(
            &plane,
            plane.side_sets().iter().next().unwrap(),
            Stress::pascals(1.5),
        )
        .map_err(|message| AssertionError { message })?;
    let extruded = Loads::<Solid<3>>::new()
        .pressure(
            &space,
            space.side_sets().iter().next().unwrap(),
            Stress::pascals(1.5),
        )
        .map_err(|message| AssertionError { message })?;
    let mut plane_residual = NodalForcesSolid::<2>::zero(4);
    let mut space_residual = NodalForcesSolid::<3>::zero(8);
    planar
        .subtract_at(Time::seconds(0.0), &x_plane, &mut plane_residual)
        .map_err(|message| AssertionError { message })?;
    extruded
        .subtract_at(Time::seconds(0.0), &x_space, &mut space_residual)
        .map_err(|message| AssertionError { message })?;
    (0..4).try_for_each(|node| {
        (0..2).try_for_each(|i| {
            Assert::default().eq_within_tols(
                plane_residual[node][i],
                &(space_residual[node][i] + space_residual[node + 4][i]),
            )
        })
    })
}

#[test]
fn the_stiffness_of_a_pressure_on_a_side_is_that_on_the_face_of_the_extruded_body()
-> Result<(), AssertionError> {
    let (plane, space) = square_and_slab(0.3)?;
    let (x_plane, x_space) = moved(0.3);
    let planar = Loads::<Solid<2>>::new()
        .pressure(
            &plane,
            plane.side_sets().iter().next().unwrap(),
            Stress::pascals(1.5),
        )
        .map_err(|message| AssertionError { message })?;
    let extruded = Loads::<Solid<3>>::new()
        .pressure(
            &space,
            space.side_sets().iter().next().unwrap(),
            Stress::pascals(1.5),
        )
        .map_err(|message| AssertionError { message })?;
    let mut plane_tangent = NodalStiffnessesSolid::<2>::zero(4);
    let mut space_tangent = NodalStiffnessesSolid::<3>::zero(8);
    planar
        .add_stiffness_at(Time::seconds(0.0), &x_plane, &mut plane_tangent)
        .map_err(|message| AssertionError { message })?;
    extruded
        .add_stiffness_at(Time::seconds(0.0), &x_space, &mut space_tangent)
        .map_err(|message| AssertionError { message })?;
    [1, 2].into_iter().try_for_each(|a| {
        [1, 2].into_iter().try_for_each(|b| {
            (0..2).try_for_each(|i| {
                (0..2).try_for_each(|j| {
                    Assert::within(1e-12).eq_within_tols(
                        plane_tangent[a][b][i][j],
                        &(space_tangent[a][b][i][j]
                            + space_tangent[a][b + 4][i][j]
                            + space_tangent[a + 4][b][i][j]
                            + space_tangent[a + 4][b + 4][i][j]),
                    )
                })
            })
        })
    })
}

#[test]
fn a_pressure_that_is_a_function_of_time_is_the_pressure_it_gives_at_that_time()
-> Result<(), AssertionError> {
    let (plane, _) = square_and_slab(0.3)?;
    let (x_plane, _) = moved(0.3);
    let side_set = plane.side_sets().iter().next().unwrap();
    let fixed = Loads::<Solid<2>>::new()
        .pressure(&plane, side_set, Stress::pascals(1.5))
        .map_err(|message| AssertionError { message })?;
    let timed = Loads::<Solid<2>>::new()
        .pressure_with(&plane, side_set, |time| {
            Stress::pascals(0.75) * time.value()
        })
        .map_err(|message| AssertionError { message })?;
    let (mut a, mut b) = (
        NodalForcesSolid::<2>::zero(4),
        NodalForcesSolid::<2>::zero(4),
    );
    fixed
        .subtract_at(Time::seconds(2.0), &x_plane, &mut a)
        .map_err(|message| AssertionError { message })?;
    timed
        .subtract_at(Time::seconds(2.0), &x_plane, &mut b)
        .map_err(|message| AssertionError { message })?;
    Assert::default().eq_within_tols(&a, &b)
}

#[test]
fn a_pressure_on_a_side_set_that_is_not_on_the_mesh_is_an_error() -> Result<(), AssertionError> {
    let (plane, _) = square_and_slab(0.3)?;
    assert!(
        Loads::<Solid<2>>::new()
            .pressure(&plane, &SideSet::new(vec![(0, 1)]), Stress::pascals(1.5))
            .is_err()
    );
    Ok(())
}

#[test]
fn a_flux_through_a_side_is_the_flux_through_the_face_of_the_extruded_body()
-> Result<(), AssertionError> {
    let (plane, space) = square_and_slab(0.3)?;
    let flux =
        Force::newtons(2.0) * (Length::meters(1.0) / Time::seconds(1.0)) / Area::square_meters(1.0);
    let planar = Loads::<Field<Temperature>>::new()
        .flux::<Power>(&plane, plane.side_sets().iter().next().unwrap(), flux)
        .map_err(|message| AssertionError { message })?;
    let extruded = Loads::<Field<Temperature>>::new()
        .flux::<Power>(&space, space.side_sets().iter().next().unwrap(), flux)
        .map_err(|message| AssertionError { message })?;
    let (mut a, mut b) = (NodalForces::<Power>::zero(4), NodalForces::<Power>::zero(8));
    planar
        .subtract_at(Time::seconds(0.0), &NodalFields::<Power>::zero(4), &mut a)
        .map_err(|message| AssertionError { message })?;
    extruded
        .subtract_at(Time::seconds(0.0), &NodalFields::<Power>::zero(8), &mut b)
        .map_err(|message| AssertionError { message })?;
    (0..4).try_for_each(|node| Assert::default().eq_within_tols(a[node], &(b[node] + b[node + 4])))
}
