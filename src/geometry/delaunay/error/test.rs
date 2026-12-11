use super::DelaunayError;

#[test]
fn an_error_says_which_points_are_at_fault() {
    assert_eq!(
        DelaunayError::NonFinite(3).to_string(),
        "Point 3 is not finite."
    );
    assert_eq!(
        DelaunayError::Duplicate([1, 4]).to_string(),
        "Points 1 and 4 are the same."
    );
    assert_eq!(
        format!("{:?}", DelaunayError::Flat),
        format!("\n{}\n", DelaunayError::Flat)
    );
}
