const DEVICE_LOADS: &str = "    #[cfg(feature = \"gpu\")]\n    pub use crate::domain::boundary::{DeviceForce, DeviceLoads};\n";
const FINITE_ELEMENT: &str = include_str!("../fem/model/mod.rs");
const VIRTUAL_ELEMENT: &str = include_str!("../vem/model/mod.rs");
const CONTINUUM_BOND: &str = include_str!("../cbm/model/mod.rs");
const PARTICLES: &str = include_str!("../sph/model/mod.rs");
const QUASI_MESHFREE: &str = include_str!("../qmm/model/mod.rs");

fn unix(text: &str) -> String {
    text.replace("\r\n", "\n")
}

fn block(facade: &str, name: &str) -> Option<String> {
    let text = format!("\n{facade}");
    let start = text.find(&format!("\npub mod {name} {{\n"))? + 1;
    let length = text[start..].find("\n}\n")? + 3;
    Some(text[start..start + length].to_string())
}

fn shared(facades: &[(&str, &str)], name: &str) {
    let blocks = facades
        .iter()
        .map(|(method, facade)| {
            let block = block(&unix(facade).replace(DEVICE_LOADS, ""), name)
                .unwrap_or_else(|| panic!("the facade of {method} has no module {name}"));
            (method, block)
        })
        .collect::<Vec<_>>();
    blocks.iter().skip(1).for_each(|(method, block)| {
        assert_eq!(
            block, &blocks[0].1,
            "the module {name} of {method} is not that of {}",
            blocks[0].0
        )
    })
}

#[test]
fn a_module_is_cut_from_the_facade_that_names_it() {
    let facade = "pub mod a {\n    pub mod b {\n        x\n    }\n}\npub mod b {\n    y\n}\n";
    assert_eq!(
        block(facade, "a").unwrap(),
        "pub mod a {\n    pub mod b {\n        x\n    }\n}\n"
    );
    assert_eq!(block(facade, "b").unwrap(), "pub mod b {\n    y\n}\n");
    assert_eq!(block(facade, "c"), None);
    assert_eq!(block("pub mod b {\n    y\n", "b"), None)
}

#[test]
fn the_facades_name_the_volumes_the_boundaries_and_the_diffusion_alike() {
    let facades = [
        ("the finite element", FINITE_ELEMENT),
        ("the virtual element", VIRTUAL_ELEMENT),
        ("the continuum bond method", CONTINUUM_BOND),
        ("the particles", PARTICLES),
        ("the quasi-meshfree method", QUASI_MESHFREE),
    ];
    ["volume", "boundary", "diffusion"]
        .iter()
        .for_each(|name| shared(&facades, name))
}

#[test]
fn the_facades_without_files_for_them_name_the_chemical_and_the_electrical_alike() {
    let facades = [
        ("the virtual element", VIRTUAL_ELEMENT),
        ("the continuum bond method", CONTINUUM_BOND),
        ("the particles", PARTICLES),
        ("the quasi-meshfree method", QUASI_MESHFREE),
    ];
    ["chemical", "electrical"]
        .iter()
        .for_each(|name| shared(&facades, name))
}

#[test]
fn the_facade_of_the_particles_is_that_of_the_continuum_bond_method() {
    [
        (CONTINUUM_BOND, PARTICLES),
        (
            include_str!("../cbm/model/solid/mod.rs"),
            include_str!("../sph/model/solid/mod.rs"),
        ),
        (
            include_str!("../cbm/model/solid/modal/mod.rs"),
            include_str!("../sph/model/solid/modal/mod.rs"),
        ),
    ]
    .iter()
    .for_each(|(continuum_bond_method, particles)| {
        assert_eq!(
            unix(continuum_bond_method).replace("pub use super::node::Weighting;\n", ""),
            unix(particles)
        )
    })
}

#[test]
fn a_facade_with_the_line_endings_of_windows_is_cut_as_one_without() {
    let facade = "pub mod a {\r\n    x\r\n}\r\n";
    assert_eq!(block(facade, "a"), None);
    assert_eq!(
        block(&unix(facade), "a").unwrap(),
        "pub mod a {\n    x\n}\n"
    )
}
