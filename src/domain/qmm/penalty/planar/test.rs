use crate::{
    constitutive::solid::PlaneStrain,
    domain::{
        Root,
        boundary::{Enforcement, Loads, Rows, Solid},
        qmm::{
            Planar, Support,
            penalty::test::{constitutive_model, stiffness},
            test::square,
        },
    },
    math::{Quantity, Tensor, optimize::NewtonRaphson},
    mechanics::ReferenceCoordinate,
};
use core::array::from_fn;

#[test]
fn an_affine_field_in_plane_strain_is_approached_as_the_stiffness_grows() {
    let mesh = square(16);
    let support = |spacing, reach| Support {
        spacing: Quantity::new(spacing),
        reach,
    };
    let discretization = Planar::new(
        &mesh,
        Quantity::new(0.5),
        support(0.3, 2.6),
        support(0.15, 3.6),
        3,
        1,
    )
    .unwrap();
    let held = |reference: &ReferenceCoordinate<2>, axis: usize| {
        [[1.1, 0.05], [-0.03, 0.9]][axis][0] * reference[0].value()
            + [[1.1, 0.05], [-0.03, 0.9]][axis][1] * reference[1].value()
            - reference[axis].value()
    };
    let error = |value: f64| {
        let [x, y] = from_fn(|axis| {
            discretization
                .penalty(
                    &mesh,
                    &mesh.exterior_faces(),
                    axis,
                    |reference| Quantity::new(held(reference, axis)),
                    stiffness(value),
                )
                .unwrap()
        });
        let loads = Loads::<Solid<2>>::new().with(x).with(y);
        let model = discretization
            .clone()
            .model(PlaneStrain(constitutive_model()));
        let coordinates = Root::root(
            &model,
            &Rows::<Solid<2>>::new(Enforcement::Elimination),
            &loads,
            NewtonRaphson::default(),
        )
        .unwrap();
        coordinates
            .iter()
            .zip(discretization.coordinates().iter())
            .flat_map(|(coordinate, reference)| {
                (0..2).map(move |c| {
                    (coordinate[c].value() - reference[c].value() - held(reference, c)).abs()
                })
            })
            .fold(0.0, f64::max)
    };
    let errors = [1e2, 1e3, 1e4].map(error);
    assert!(errors[1] < errors[0] / 5.0, "{errors:?}");
    assert!(errors[2] < errors[1] / 5.0, "{errors:?}");
}
