use super::describe;

#[test]
fn the_statuses_of_the_header_are_named_in_its_order() {
    let names = (0..8).map(describe).collect::<Vec<_>>();
    assert!(names[2].contains("out of memory"));
    assert_eq!(names[3], "invalid value");
    assert_eq!(names[5], "execution failed");
}

#[test]
fn a_status_that_is_not_in_the_header_says_so() {
    assert!(describe(8).contains("not a status"));
    assert!(describe(-1).contains("not a status"));
}
