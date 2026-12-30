use super::{Interior, Sizing};
use crate::units::Length;

#[test]
fn a_setting_that_is_not_positive_and_finite_is_not_valid() {
    assert!(Interior::new().is_valid());
    for number in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(!Interior::new().ratio(number).is_valid());
        assert!(!Interior::new().spacing(number).is_valid());
        let size = Sizing::Uniform(Length::meters(number));
        assert!(!Interior::new().size(size).is_valid());
    }
}

#[test]
fn what_is_set_is_what_is_asked() {
    let size = Sizing::Uniform(Length::meters(2.0));
    let settings = Interior::new()
        .ratio(3.0)
        .spacing(0.5)
        .points(7)
        .rounds(2)
        .size(size);
    assert_eq!(
        settings,
        Interior {
            ratio: 3.0,
            spacing: 0.5,
            points: 7,
            rounds: 2,
            size,
        }
    );
}
