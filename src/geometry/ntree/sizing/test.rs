use crate::{
    geometry::{
        mesh::{
            Tessellation,
            test::{sphere, watertight},
        },
        ntree::{CurvatureSizing, Octree, Sizing},
    },
    math::Quantity,
};

#[test]
fn a_size_field_knows_the_depth_it_asks_for() {
    let tessellation = watertight(sphere(4, 8, 2.0));
    let ordinary = Sizing::new(&tessellation, 4.0, CurvatureSizing::default(), 0);
    assert!(ordinary.levels() <= 15);
    assert!(ordinary.fits::<u16>());
    assert!(Octree::<u16, usize>::refine(&ordinary).is_ok());
    let deep = Sizing::new(&tessellation, 1.0e6, CurvatureSizing::default(), 0);
    assert!(deep.levels() > 15);
    assert!(!deep.fits::<u16>());
    assert!(deep.fits::<u32>());
    assert_eq!(
        Octree::<u16, usize>::refine(&deep).err(),
        Some("sizing field exceeds maximum octree depth")
    );
}

#[test]
fn a_thickness_floor_limits_the_depth_it_asks_for() {
    let tessellation = watertight(sphere(4, 8, 2.0));
    let free = Sizing::new(&tessellation, 4.0, CurvatureSizing::default(), 0);
    let below = Sizing::new(
        &tessellation,
        4.0,
        CurvatureSizing {
            thickness_floor: Some(Quantity::new(1.0e-6)),
            ..Default::default()
        },
        0,
    );
    assert_eq!(below.levels(), free.levels());
    assert_eq!(below.targets, free.targets);
    let above = Sizing::new(
        &tessellation,
        4.0,
        CurvatureSizing {
            thickness_floor: Some(Quantity::new(16.0)),
            ..Default::default()
        },
        0,
    );
    assert!(above.levels() < free.levels());
}

#[test]
fn a_thickness_floor_leaves_unmeasured_nodes_alone() {
    let sphere = sphere(4, 8, 2.0);
    let mut points = sphere
        .mesh()
        .coordinates()
        .into_iter()
        .map(|point| [point[0].value(), point[1].value(), point[2].value()])
        .collect::<Vec<_>>();
    let faces = sphere
        .mesh()
        .connectivities()
        .iter()
        .flatten()
        .map(|face| [face[0], face[1], face[2]])
        .collect::<Vec<_>>();
    points.push([4.0, 0.0, 0.0]);
    let tessellation = watertight(Tessellation::from((faces, points)));
    let free = Sizing::new(&tessellation, 4.0, CurvatureSizing::default(), 0);
    let below = Sizing::new(
        &tessellation,
        4.0,
        CurvatureSizing {
            thickness_floor: Some(Quantity::new(1.0e-6)),
            ..Default::default()
        },
        0,
    );
    assert_eq!(below.levels(), free.levels());
    assert_eq!(below.targets, free.targets);
}

#[test]
fn a_scale_for_each_triangle_refines_only_where_it_is_finer() {
    let tessellation = watertight(sphere(8, 16, 2.0));
    let surface = tessellation.tessellation();
    let upper: Vec<bool> = surface
        .mesh()
        .connectivities()
        .iter()
        .flatten()
        .map(|face| {
            face.iter()
                .map(|&node| surface.mesh().coordinates()[node][2])
                .fold(Quantity::default(), |sum, z| sum + z)
                > Quantity::default()
        })
        .collect();
    let sized = |upper_scale: f64, lower_scale: f64| {
        let scales = upper
            .iter()
            .map(|&up| if up { upper_scale } else { lower_scale })
            .collect();
        let sizing = Sizing::of(surface, scales, CurvatureSizing::default(), 0);
        let octree = Octree::<u16, usize>::refine(&sizing).unwrap();
        (sizing.levels(), sizing.min_length, octree.nodes.len())
    };
    let coarse = sized(2.0, 2.0);
    let mixed = sized(2.0, 8.0);
    let fine = sized(8.0, 8.0);
    assert_eq!(mixed.0, fine.0);
    assert_eq!(mixed.1, fine.1);
    assert!(coarse.2 < mixed.2);
    assert!(mixed.2 < fine.2);
    let uniform = Sizing::new(&tessellation, 2.0, CurvatureSizing::default(), 0);
    assert_eq!(uniform.levels(), coarse.0);
    assert_eq!(uniform.min_length, coarse.1);
}
