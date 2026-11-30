use super::lighter_node;

#[test]
fn a_node_may_have_the_assembled_mass_or_more_but_not_less() {
    let assembled = [1.0, 2.0, 0.0];
    assert_eq!(lighter_node([1.0, 2.0, 0.0], &assembled), None);
    assert_eq!(lighter_node([1.0 - 1e-12, 5.0, 3.0], &assembled), None);
    assert_eq!(lighter_node([1.0, 2.0 - 1e-6, 0.0], &assembled), Some(1));
}

#[test]
fn a_mass_that_is_not_a_number_is_less() {
    assert_eq!(lighter_node([f64::NAN], &[1.0]), Some(0));
}
