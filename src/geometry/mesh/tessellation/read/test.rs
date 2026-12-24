use super::{read_ascii, read_binary};
use crate::{
    geometry::{
        Coordinate, Direction,
        mesh::{
            Connectivity, Watertight,
            tessellation::{Tessellation, from::test::tessellation as fixture, write::Stl},
        },
        oracle::SolidOracle,
    },
    io::Write,
    math::{
        Quantity, Tensor,
        assert::{Assert, AssertionError},
    },
};
use std::{
    fs::{read_to_string, write},
    io::Error as ErrorIO,
    path::Path,
};

type Facet = ([f64; 3], [[f64; 3]; 3]);

const TRIANGLE: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

fn ascii(facets: &[Facet]) -> Result<Tessellation, ErrorIO> {
    let join = |vector: &[f64; 3]| vector.map(|entry| entry.to_string()).join(" ");
    let body: String = facets
        .iter()
        .map(|(normal, vertices)| {
            let loops: String = vertices
                .iter()
                .map(|vertex| format!("vertex {}\n", join(vertex)))
                .collect();
            format!(
                "facet normal {}\nouter loop\n{loops}endloop\nendfacet\n",
                join(normal)
            )
        })
        .collect();
    read_ascii(&format!("solid test\n{body}endsolid test\n"))
}

fn binary_from(facets: &[Facet]) -> Result<Tessellation, ErrorIO> {
    let bytes: Vec<u8> = facets
        .iter()
        .flat_map(|(normal, vertices)| {
            normal
                .iter()
                .chain(vertices.iter().flatten())
                .flat_map(|&entry| (entry as f32).to_le_bytes())
                .chain([0, 0])
        })
        .collect();
    read_binary(bytes.as_slice(), facets.len())
}

fn message(result: Result<Tessellation, ErrorIO>) -> String {
    result.err().expect("the facets were accepted").to_string()
}

fn box_facets(replace: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<Facet> {
    facets(&fixture())
        .iter()
        .map(|(normal, vertices)| {
            (
                replace([0, 1, 2].map(|i| normal[i].value())),
                [0, 1, 2].map(|j| [0, 1, 2].map(|i| vertices[j][i].value())),
            )
        })
        .collect()
}

fn facets(tessellation: &Tessellation) -> Vec<(Direction<3>, [Coordinate<3>; 3])> {
    tessellation
        .mesh()
        .connectivities()
        .iter()
        .zip(tessellation.normals().iter())
        .flat_map(|(connectivity, normals)| match connectivity {
            Connectivity::Triangular(triangles) => triangles
                .iter()
                .zip(normals.iter())
                .map(|(nodes, normal)| {
                    (
                        normal.clone(),
                        nodes.map(|node| tessellation.mesh().coordinates()[node].clone()),
                    )
                })
                .collect::<Vec<_>>(),
            _ => panic!("expected Triangular block"),
        })
        .collect()
}

fn assert_facets(tessellation: &Tessellation) -> Result<(), AssertionError> {
    facets(tessellation)
        .iter()
        .zip(facets(&fixture()).iter())
        .try_for_each(
            |((normal, vertices), (normal_expected, vertices_expected))| {
                Assert::eq(normal, normal_expected)?;
                vertices
                    .iter()
                    .zip(vertices_expected.iter())
                    .try_for_each(|(vertex, vertex_expected)| Assert::eq(vertex, vertex_expected))
            },
        )
}

#[test]
fn binary() -> Result<(), AssertionError> {
    fixture().write(Stl::Binary("target/read_binary.stl"))?;
    assert_facets(&Tessellation::try_from(Path::new(
        "target/read_binary.stl",
    ))?)
}

#[test]
fn ascii_file() -> Result<(), AssertionError> {
    fixture().write(Stl::Ascii("target/read_ascii.stl"))?;
    assert_facets(&Tessellation::try_from(Path::new("target/read_ascii.stl"))?)
}

#[test]
fn ascii_missing_keyword() -> Result<(), AssertionError> {
    fixture().write(Stl::Ascii("target/read_ascii_invalid.stl"))?;
    let contents = read_to_string("target/read_ascii_invalid.stl")?.replace("endloop", "loopend");
    write("target/read_ascii_invalid.stl", contents)?;
    assert!(Tessellation::try_from(Path::new("target/read_ascii_invalid.stl")).is_err());
    Ok(())
}

#[test]
fn zero_normals_come_from_the_vertex_order() -> Result<(), AssertionError> {
    let facets = box_facets(|_| [0.0; 3]);
    assert_facets(&ascii(&facets)?)?;
    assert_facets(&binary_from(&facets)?)
}

#[test]
fn zero_normals_leave_the_inside_inside() -> Result<(), AssertionError> {
    let tessellation = ascii(&box_facets(|_| [0.0; 3]))?;
    let nodes = tessellation.mesh().coordinates();
    let centre = nodes.iter().cloned().sum::<Coordinate<3>>() / nodes.len() as f64;
    let watertight = Watertight::try_from(tessellation).expect("the box is watertight");
    assert!(watertight.signed_distance(&centre) < Quantity::default());
    Ok(())
}

#[test]
fn an_imprecise_normal_is_replaced() -> Result<(), AssertionError> {
    let facets = box_facets(|[x, y, z]| [2.0 * x + 0.1, 2.0 * y + 0.1, 2.0 * z + 0.1]);
    assert_facets(&ascii(&facets)?)?;
    assert_facets(&binary_from(&facets)?)
}

#[test]
fn an_opposing_normal_is_an_error() {
    let facets = [
        ([0.0, 0.0, 1.0], TRIANGLE),
        ([0.0, 0.0, -1.0], TRIANGLE),
        ([0.0, 0.0, -1.0], TRIANGLE),
    ];
    [ascii(&facets), binary_from(&facets)]
        .into_iter()
        .for_each(|result| {
            let message = message(result);
            assert!(message.starts_with("2 of 3 facet normals"), "{message}");
            assert!(message.contains("first at facet 1"), "{message}");
        })
}

#[test]
fn a_perpendicular_normal_is_an_error() {
    assert!(ascii(&[([1.0, 0.0, 0.0], TRIANGLE)]).is_err())
}

#[test]
fn a_normal_that_is_not_finite_is_an_error() {
    [f64::NAN, f64::INFINITY]
        .into_iter()
        .for_each(|entry| assert!(ascii(&[([0.0, 0.0, entry], TRIANGLE)]).is_err()))
}

#[test]
fn a_degenerate_facet_may_have_any_finite_normal() -> Result<(), AssertionError> {
    let line = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    ascii(&[([0.0, 0.0, 1.0], line)])?;
    ascii(&[([0.0; 3], line)])?;
    Ok(())
}

#[test]
fn a_normal_that_is_not_finite_is_an_error_on_a_facet_too_small_to_judge() {
    let line = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let sliver = [
        [1000.0, 0.0, 0.0],
        [1001.0, 0.0, 0.0],
        [1000.5, 1.0e-4, 0.0],
    ];
    [line, sliver].into_iter().for_each(|vertices| {
        let facets = [([f64::NAN; 3], vertices)];
        assert!(ascii(&facets).is_err());
        assert!(binary_from(&facets).is_err())
    })
}

#[test]
fn a_negative_zero_is_the_same_vertex_as_zero() -> Result<(), AssertionError> {
    let facets = box_facets(|normal| normal)
        .into_iter()
        .enumerate()
        .map(|(index, (normal, vertices))| {
            let signed = |entry: f64| {
                if index % 2 == 0 && entry == 0.0 {
                    -0.0
                } else {
                    entry
                }
            };
            (normal, vertices.map(|vertex| vertex.map(signed)))
        })
        .collect::<Vec<_>>();
    [ascii(&facets)?, binary_from(&facets)?]
        .into_iter()
        .for_each(|tessellation| {
            assert_eq!(tessellation.mesh().number_of_nodes(), 8);
            assert!(Watertight::try_from(tessellation).is_ok())
        });
    Ok(())
}

#[test]
fn a_sliver_below_the_resolution_of_its_coordinates_is_not_judged() -> Result<(), AssertionError> {
    let sliver = |height: f64| {
        [
            [1000.0, 0.0, 0.0],
            [1001.0, 0.0, 0.0],
            [1000.5, height, 0.0],
        ]
    };
    ascii(&[([0.0, 0.0, -1.0], sliver(1.0e-4))])?;
    assert!(ascii(&[([0.0, 0.0, -1.0], sliver(1.0e-2))]).is_err());
    Ok(())
}

#[test]
fn a_small_facet_near_the_origin_is_judged() {
    let small = TRIANGLE.map(|vertex| vertex.map(|entry| 1.0e-9 * entry));
    assert!(ascii(&[([0.0, 0.0, -1.0], small)]).is_err())
}

#[test]
fn a_degenerate_facet_survives_a_round_trip() -> Result<(), AssertionError> {
    let line = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let tessellation = ascii(&[([0.0; 3], line)])?;
    tessellation.write(Stl::Ascii("target/read_degenerate_ascii.stl"))?;
    tessellation.write(Stl::Binary("target/read_degenerate_binary.stl"))?;
    Tessellation::try_from(Path::new("target/read_degenerate_ascii.stl"))?;
    Tessellation::try_from(Path::new("target/read_degenerate_binary.stl"))?;
    Ok(())
}
