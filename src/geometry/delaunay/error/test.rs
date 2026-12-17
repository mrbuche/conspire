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

#[test]
fn an_error_of_a_surface_says_which_triangle_or_segment_is_at_fault() {
    assert_eq!(
        DelaunayError::Unsupported.to_string(),
        "That kind of boundary is not supported yet."
    );
    assert_eq!(
        DelaunayError::Unrecovered([1, 2, 3]).to_string(),
        "The triangle of points 1, 2 and 3 could not be recovered."
    );
    assert_eq!(
        DelaunayError::UnrecoveredSegment([4, 5]).to_string(),
        "The segment from point 4 to point 5 could not be recovered."
    );
}
