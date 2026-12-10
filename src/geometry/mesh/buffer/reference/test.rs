use super::super::{
    targeted::test::{cylinder, oblique_ridge},
    test::bar,
};
use super::manifold_boundary;
use crate::{
    geometry::{
        mesh::{
            Connectivity, Dualization, Fitting, Mesh, Tessellation, Verdict, Watertight,
            test::{cuboid, sphere},
        },
        ntree::{Balance, Balancing, CurvatureSizing, Octree, Pairing, sizing::test::ROOT_MARGIN},
    },
    math::{
        Quantity, Scalar, Tensor,
        assert::{Assert, AssertionError},
    },
};
use core::mem::discriminant;

const FITTINGS: [Fitting; 2] = [Fitting::Soft, Fitting::Snap];

fn ball() -> Tessellation {
    sphere(24, 48, 0.25)
}

fn cube() -> Tessellation {
    cuboid([-0.5; 3], [0.5; 3])
}

fn ridge() -> Tessellation {
    oblique_ridge(40.0_f64.to_radians())
}

fn lattice(target: &Tessellation, spacing: Scalar) -> Mesh<3> {
    let (mut mesh, _) = target.lattice_background(Quantity::new(spacing)).unwrap();
    target.trim(&mut mesh).unwrap();
    mesh
}

fn dual(target: &Tessellation, scale: Scalar) -> Mesh<3> {
    let (mut mesh, _) = Watertight::new(target.clone_surface())
        .unwrap()
        .dual_background(Balancing::Strong(1), scale, None, ROOT_MARGIN)
        .unwrap();
    target.trim(&mut mesh).unwrap();
    mesh
}

fn octree(target: &Tessellation, balancing: Balancing, scale: Scalar) -> Mesh<3> {
    let mut octree = Octree::<u16, usize>::from_features(
        &Watertight::new(target.clone_surface()).unwrap(),
        scale,
        CurvatureSizing {
            tolerance: None,
            ..Default::default()
        },
        ROOT_MARGIN,
    )
    .unwrap();
    octree.equilibrate(balancing, Pairing::Regular).unwrap();
    let mut mesh = octree.dualize();
    target.trim(&mut mesh).unwrap();
    mesh
}

fn lattice_tets(target: &Tessellation, spacing: Scalar) -> Mesh<3> {
    let (mut mesh, _) = target
        .lattice_tet_background(Quantity::new(spacing))
        .unwrap();
    target.trim(&mut mesh).unwrap();
    mesh
}

fn octree_tets(target: &Tessellation, scale: Scalar) -> Mesh<3> {
    let (mut mesh, _) = Watertight::new(target.clone_surface())
        .unwrap()
        .octree_tet_background(
            Balancing::Strong(1),
            Pairing::Regular,
            scale,
            None,
            ROOT_MARGIN,
        )
        .unwrap();
    target.trim(&mut mesh).unwrap();
    mesh
}

trait CloneSurface {
    fn clone_surface(&self) -> Tessellation;
}

impl CloneSurface for Tessellation {
    fn clone_surface(&self) -> Tessellation {
        let mesh = self.mesh();
        let faces: Vec<[usize; 3]> = mesh
            .connectivities()
            .iter()
            .flatten()
            .map(|nodes| [nodes[0], nodes[1], nodes[2]])
            .collect();
        let points: Vec<_> = mesh.coordinates().iter().cloned().collect();
        (faces, points).into()
    }
}

/// The meshes are the same to the last bit: blocks, labels, connectivity and coordinates.
fn assert_same(
    live: Result<Mesh<3>, &'static str>,
    frozen: Result<Mesh<3>, &'static str>,
    case: &str,
) {
    let (live, frozen) = match (live, frozen) {
        (Ok(live), Ok(frozen)) => (live, frozen),
        (live, frozen) => {
            assert_eq!(live.err(), frozen.err(), "{case}");
            return;
        }
    };
    assert_eq!(live.block_labels(), frozen.block_labels(), "{case}");
    assert_eq!(
        live.number_of_element_blocks(),
        frozen.number_of_element_blocks(),
        "{case}"
    );
    live.connectivities()
        .iter()
        .zip(frozen.connectivities())
        .for_each(|(a, b): (&Connectivity, &Connectivity)| {
            assert_eq!(discriminant(a), discriminant(b), "{case}");
            assert!(a.iter().eq(b.iter()), "{case}: connectivity");
        });
    assert_eq!(live.number_of_nodes(), frozen.number_of_nodes(), "{case}");
    live.coordinates()
        .iter()
        .zip(frozen.coordinates().iter())
        .enumerate()
        .for_each(|(node, (a, b))| {
            (0..3).for_each(|axis| {
                assert_eq!(
                    a[axis].value().to_bits(),
                    b[axis].value().to_bits(),
                    "{case}: node {node}"
                )
            })
        });
}

fn hexahedra(name: &str, target: &Tessellation, background: impl Fn() -> Mesh<3>) {
    FITTINGS.into_iter().for_each(|fitting| {
        assert_same(
            background().buffer(target, fitting),
            background().frozen_buffer(target, fitting),
            &format!("{name} {fitting:?}"),
        );
        assert_same(
            background().buffer_targeted(target, fitting, 0.2),
            background().frozen_buffer_targeted(target, fitting, 0.2),
            &format!("{name} targeted {fitting:?}"),
        );
    })
}

fn tetrahedra(name: &str, target: &Tessellation, background: impl Fn() -> Mesh<3>) {
    FITTINGS.into_iter().for_each(|fitting| {
        assert_same(
            background().buffer_tets(target, fitting),
            background().frozen_buffer_tets(target, fitting),
            &format!("{name} {fitting:?}"),
        )
    })
}

#[test]
fn the_buffer_of_a_ball_is_unchanged() {
    let target = ball();
    hexahedra("lattice", &target, || lattice(&target, 0.05));
    hexahedra("dual", &target, || dual(&target, 10.0));
    hexahedra("strong octree", &target, || {
        octree(&target, Balancing::Strong(1), 8.0)
    });
    hexahedra("weak octree", &target, || {
        octree(&target, Balancing::Weak(1), 8.0)
    });
    tetrahedra("lattice tets", &target, || lattice_tets(&target, 0.07));
    tetrahedra("octree tets", &target, || octree_tets(&target, 6.0));
}

#[test]
fn the_buffer_of_a_box_is_unchanged() {
    let target = cube();
    hexahedra("lattice", &target, || lattice(&target, 0.13));
    hexahedra("dual", &target, || dual(&target, 6.0));
    tetrahedra("lattice tets", &target, || lattice_tets(&target, 0.2));
}

#[test]
fn the_buffer_is_unchanged_where_cells_are_restricted_away() {
    let target = ridge();
    let mut mesh = lattice(&target, 0.2);
    let before = mesh.number_of_elements();
    mesh.frozen_restrict().unwrap();
    assert!(mesh.number_of_elements() < before);
    hexahedra("ridge", &target, || lattice(&target, 0.2));
    hexahedra("coarse ridge", &target, || lattice(&target, 0.35));
}

#[test]
fn the_buffer_is_unchanged_where_pinched_tetrahedra_are_removed() {
    let target = bar();
    let mesh = lattice_tets(&target, 0.1);
    let before = mesh.number_of_elements();
    assert!(manifold_boundary(mesh).unwrap().number_of_elements() < before);
    tetrahedra("bar", &target, || lattice_tets(&target, 0.1));
}

#[test]
fn the_buffer_is_unchanged_where_pyramids_replace_hexahedra() {
    let target = cylinder(1.5, 2.0, 32);
    let fans = lattice(&target, 0.35)
        .frozen_buffer_targeted(&target, Fitting::Snap, 0.1)
        .unwrap();
    assert_eq!(fans.number_of_element_blocks(), 2);
    assert_same(
        lattice(&target, 0.35).buffer_targeted(&target, Fitting::Snap, 0.1),
        Ok(fans),
        "cylinder",
    );
}

fn anchor(mesh: Mesh<3>) -> (usize, usize, Scalar, Scalar) {
    (
        mesh.number_of_elements(),
        mesh.number_of_nodes(),
        mesh.minimum_scaled_jacobians()
            .iter()
            .flatten()
            .copied()
            .fold(Scalar::INFINITY, Scalar::min),
        mesh.volumes().iter().flatten().sum(),
    )
}

/// The steps the copy above shares with the live code, the trim and the fit sweeps, are checked
/// against numbers recorded when the copy was made.
#[test]
fn the_buffer_gives_the_recorded_counts_quality_and_volume() -> Result<(), AssertionError> {
    let (ball, ridge, bar) = (ball(), ridge(), bar());
    let found = [
        anchor(dual(&ball, 10.0).buffer(&ball, Fitting::Soft)?),
        anchor(lattice(&ridge, 0.2).buffer(&ridge, Fitting::Snap)?),
        anchor(lattice_tets(&bar, 0.1).buffer_tets(&bar, Fitting::Soft)?),
    ];
    let recorded: [(usize, usize, Scalar, Scalar); 3] = [
        (1357, 1696, 0.5677, 0.06524),
        (573, 778, 0.0912, 2.9803),
        (3413, 774, 0.0955, 0.2716),
    ];
    for ((elements, nodes, quality, volume), expected) in found.into_iter().zip(recorded) {
        assert_eq!((elements, nodes), (expected.0, expected.1));
        Assert::within(1.0e-3).eq_within_tols(quality, expected.2)?;
        Assert::within(1.0e-3).eq_within_tols(volume, expected.3)?;
    }
    Ok(())
}
