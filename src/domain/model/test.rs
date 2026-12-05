const DEVICE_LOADS: &str = "    #[cfg(feature = \"gpu\")]\n    pub use crate::domain::boundary::{DeviceForce, DeviceLoads};\n";
const FINITE_ELEMENT: &str = include_str!("../fem/model/mod.rs");
const VIRTUAL_ELEMENT: &str = include_str!("../vem/model/mod.rs");
const CONTINUUM_BOND: &str = include_str!("../cbm/model/mod.rs");
const PARTICLES: &str = include_str!("../sph/model/mod.rs");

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
            let block = block(&facade.replace(DEVICE_LOADS, ""), name)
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
    ];
    ["chemical", "electrical"]
        .iter()
        .for_each(|name| shared(&facades, name))
}

#[test]
fn the_facade_of_the_particles_is_that_of_the_continuum_bond_method() {
    [
        (
            CONTINUUM_BOND.replace("pub use super::node::Weighting;\n", ""),
            PARTICLES,
        ),
        (
            include_str!("../cbm/model/solid/mod.rs").to_string(),
            include_str!("../sph/model/solid/mod.rs"),
        ),
        (
            include_str!("../cbm/model/solid/modal/mod.rs").to_string(),
            include_str!("../sph/model/solid/modal/mod.rs"),
        ),
    ]
    .iter()
    .for_each(|(continuum_bond_method, particles)| assert_eq!(continuum_bond_method, particles))
}
