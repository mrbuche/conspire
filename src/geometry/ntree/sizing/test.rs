use crate::geometry::{
    mesh::test::sphere,
    ntree::{CurvatureSizing, Octree, SeparationSizing, Sizing},
};

#[test]
fn a_size_field_knows_the_depth_it_asks_for() {
    let tessellation = sphere(4, 8, 2.0);
    let ordinary = Sizing::new(
        &tessellation,
        4.0,
        CurvatureSizing::default(),
        SeparationSizing::default(),
        0,
    );
    assert!(ordinary.levels() <= 15);
    assert!(ordinary.fits::<u16>());
    assert!(Octree::<u16, usize>::refine(&ordinary).is_ok());
    let deep = Sizing::new(
        &tessellation,
        1.0e6,
        CurvatureSizing::default(),
        SeparationSizing::default(),
        0,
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
fn the_cell_sizes_on_offer_do_not_move_with_the_scale() {
    let tessellation = sphere(4, 8, 2.0);
    let root = |scale: f64| {
        let sizing = Sizing::new(
            &tessellation,
            scale,
            CurvatureSizing::default(),
            SeparationSizing::default(),
            0,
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
fn the_finest_cell_is_no_larger_than_the_finest_size_asked_for() {
    let tessellation = sphere(4, 8, 2.0);
    [1.0, 2.5, 4.0, 7.3, 16.0].into_iter().for_each(|scale| {
        let sizing = Sizing::new(
            &tessellation,
            scale,
            CurvatureSizing::default(),
            SeparationSizing::default(),
            0,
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
