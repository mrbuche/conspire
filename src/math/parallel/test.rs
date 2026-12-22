use super::{parallel_map, parallel_map_init, thread_count};
use crate::math::FxHashSet;
use core::{
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};
use std::{
    sync::Mutex,
    thread::{available_parallelism, current, sleep},
};

#[test]
fn thread_count_is_at_least_one_and_at_most_the_parallelism() {
    let available = available_parallelism().map_or(1, |threads| threads.get());
    assert_eq!(thread_count(0), 1);
    assert_eq!(thread_count(1), 1);
    assert_eq!(thread_count(usize::MAX), available);
}

#[test]
fn results_keep_the_order_of_the_items() {
    let items: Vec<usize> = (0..300).collect();
    let squares = parallel_map_init(
        &items,
        usize::MAX,
        || (),
        |_, &item| {
            sleep(Duration::from_micros(item as u64 % 7 * 40));
            item * item
        },
    );
    assert_eq!(
        squares,
        items.iter().map(|item| item * item).collect::<Vec<_>>()
    );
}

#[test]
fn threads_agree_with_the_serial_map() {
    let items: Vec<usize> = (0..257).collect();
    let work = |state: &mut usize, &item: &usize| {
        *state += 1;
        item * 3 + 1
    };
    assert_eq!(
        parallel_map_init(&items, 1, || 0, work),
        parallel_map_init(&items, usize::MAX, || 0, work)
    );
}

#[test]
fn state_is_built_once_per_thread() {
    let items: Vec<usize> = (0..500).collect();
    let built = AtomicUsize::new(0);
    parallel_map_init(
        &items,
        usize::MAX,
        || built.fetch_add(1, Ordering::Relaxed),
        |_, &item| item,
    );
    let built = built.into_inner();
    assert!((1..=thread_count(usize::MAX)).contains(&built), "{built}");
}

#[test]
fn nothing_to_map() {
    let items: Vec<usize> = Vec::new();
    assert!(parallel_map_init(&items, usize::MAX, || (), |_, &item| item).is_empty());
}

#[test]
fn parallel_map_keeps_item_order_under_uneven_work() {
    let items: Vec<usize> = (0..53).collect();
    let mapped = parallel_map(&items, 4, |&item| {
        if item % 7 == 0 {
            sleep(Duration::from_millis(3));
        }
        item * item
    });
    assert_eq!(mapped, items.iter().map(|&i| i * i).collect::<Vec<_>>());
}

#[test]
fn parallel_map_uses_no_more_than_the_thread_cap() {
    let items: Vec<usize> = (0..64).collect();
    let threads = Mutex::new(FxHashSet::default());
    let max_threads = 4;
    parallel_map(&items, max_threads, |_| {
        threads.lock().unwrap().insert(current().id());
        sleep(Duration::from_millis(2));
    });
    let used = threads.lock().unwrap().len();
    assert!(used <= max_threads, "used {used} threads");
    if available_parallelism().map_or(1, |n| n.get()) > 1 {
        assert!(used > 1, "never left the calling thread");
    }
}
