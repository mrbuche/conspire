use super::Estimates;
use crate::math::integrate::IntegrationError;

#[test]
fn an_interval_of_zero_is_refused() {
    assert!(matches!(
        Estimates::<usize>::new(0),
        Err(IntegrationError::Intermediate(message)) if message.contains("at least one")
    ));
}

#[test]
fn an_estimate_is_made_anew_every_interval_starting_with_the_first() {
    let mut estimates = Estimates::new(3).unwrap();
    let found: Vec<_> = (0..7)
        .map(|evaluation| estimates.at_evaluation(|| Ok(evaluation)).unwrap())
        .collect();
    assert_eq!(found, [0, 0, 0, 3, 3, 3, 6]);
}

#[test]
fn an_estimate_that_fails_is_made_again() {
    let mut estimates = Estimates::new(2).unwrap();
    assert!(estimates.at_evaluation(|| Err("no".to_string())).is_err());
    assert_eq!(estimates.at_evaluation(|| Ok(1)), Ok(1));
    assert_eq!(estimates.at_evaluation(|| Ok(2)), Ok(1));
}
