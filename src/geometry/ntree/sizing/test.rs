use crate::{
    geometry::{
        mesh::{
            Interfaces, Tessellation,
            test::{sphere, watertight},
        },
        ntree::{Balancing, CurvatureSizing, Octree, Pairing, Sizing},
    },
    math::{Quantity, Scalar},
};

pub const ROOT_MARGIN: Scalar = 0.25;
pub const CUT_MARGIN: Scalar = 2.25;

#[test]
fn a_size_field_knows_the_depth_it_asks_for() {
    let tessellation = watertight(sphere(4, 8, 2.0));
    let ordinary = Sizing::new(&tessellation, 4.0, CurvatureSizing::default(), ROOT_MARGIN);
    assert!(ordinary.levels() <= 15);
    assert!(ordinary.fits::<u16>());
    assert!(Octree::<u16, usize>::refine(&ordinary).is_ok());
    let deep = Sizing::new(
        &tessellation,
        1.0e6,
        CurvatureSizing::default(),
        ROOT_MARGIN,
    );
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
    let free = Sizing::new(&tessellation, 4.0, CurvatureSizing::default(), ROOT_MARGIN);
    let below = Sizing::new(
        &tessellation,
        4.0,
        CurvatureSizing {
            thickness_floor: Some(Quantity::new(1.0e-6)),
            ..Default::default()
        },
        ROOT_MARGIN,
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
        ROOT_MARGIN,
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
    let free = Sizing::new(&tessellation, 4.0, CurvatureSizing::default(), ROOT_MARGIN);
    let below = Sizing::new(
        &tessellation,
        4.0,
        CurvatureSizing {
            thickness_floor: Some(Quantity::new(1.0e-6)),
            ..Default::default()
        },
        ROOT_MARGIN,
    );
    assert_eq!(below.levels(), free.levels());
    assert_eq!(below.targets, free.targets);
}

#[test]
fn the_cell_sizes_on_offer_do_not_move_with_the_scale() {
    let tessellation = watertight(sphere(4, 8, 2.0));
    let root = |scale: f64| {
        let sizing = Sizing::new(
            &tessellation,
            scale,
            CurvatureSizing::default(),
            ROOT_MARGIN,
        );
        let cells = (1_u64 << sizing.levels()) as f64;
        (sizing.min_length * cells).value()
    };
    let expected = root(1.0);
    (10..=400).for_each(|step| {
        let scale = step as f64 / 10.0;
        let size = root(scale);
        assert!(
            (size - expected).abs() <= 1.0e-12 * expected,
            "the root is {size} at scale {scale}, not {expected}"
        )
    });
}

#[test]
fn a_margin_sets_the_size_of_the_root() {
    let tessellation = watertight(sphere(4, 8, 2.0));
    let root = |margin| {
        let sizing = Sizing::new(&tessellation, 4.0, CurvatureSizing::default(), margin);
        (sizing.min_length * (1_u64 << sizing.levels()) as f64).value()
    };
    let extent = root(ROOT_MARGIN) / (1.0 + ROOT_MARGIN);
    [ROOT_MARGIN, CUT_MARGIN, 3.0]
        .into_iter()
        .for_each(|margin| {
            let size = root(margin);
            let expected = (1.0 + margin) * extent;
            assert!(
                (size - expected).abs() <= 1.0e-12 * expected,
                "the root is {size} for a margin of {margin}, not {expected}"
            )
        });
}

#[test]
fn a_margin_that_is_not_positive_is_refused() {
    let tessellation = watertight(sphere(4, 8, 2.0));
    let interfaces = Interfaces::new(vec![watertight(sphere(4, 8, 2.0))]).unwrap();
    let refused = Some("the margin of the root must be positive");
    let balancing = Balancing::Strong(1);
    [0.0, -1.0, f64::NAN].into_iter().for_each(|margin| {
        let curvature = CurvatureSizing::default();
        assert_eq!(
            Octree::<u16, usize>::from_features(&tessellation, 4.0, curvature, margin).err(),
            refused
        );
        assert_eq!(
            tessellation
                .dual_background(balancing, 4.0, None, margin)
                .err(),
            refused
        );
        assert_eq!(
            tessellation
                .octree_background(balancing, 4.0, None, margin)
                .err(),
            refused
        );
        assert_eq!(
            tessellation
                .octree_tet_background(balancing, Pairing::None, 4.0, None, margin)
                .err(),
            refused
        );
        assert_eq!(
            interfaces
                .octree_tet_background(balancing, Pairing::None, &[4.0], None, margin)
                .err(),
            refused
        );
    });
}

#[test]
fn the_finest_cell_is_no_larger_than_the_finest_size_asked_for() {
    let tessellation = watertight(sphere(4, 8, 2.0));
    [1.0, 2.5, 4.0, 7.3, 16.0].into_iter().for_each(|scale| {
        let sizing = Sizing::new(
            &tessellation,
            scale,
            CurvatureSizing::default(),
            ROOT_MARGIN,
        );
        let asked = sizing
            .targets
            .iter()
            .fold(f64::INFINITY, |least, target| least.min(target.value()))
            / scale;
        assert!(
            sizing.min_length.value() <= asked * (1.0 + 1.0e-12),
            "the finest cell is {} at scale {scale}, above the {asked} asked for",
            sizing.min_length.value()
        )
    });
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
        let sizing = Sizing::of(surface, scales, CurvatureSizing::default(), ROOT_MARGIN);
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
    let uniform = Sizing::new(&tessellation, 2.0, CurvatureSizing::default(), ROOT_MARGIN);
    assert_eq!(uniform.levels(), coarse.0);
    assert_eq!(uniform.min_length, coarse.1);
}
