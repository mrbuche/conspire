//! What parallel assembly shares between the frameworks.

mod pool;
#[cfg(test)]
mod test;

use crate::domain::block::element::Items;
use core::{convert::Infallible, ops::Range};
use pool::Pool;
use std::{sync::Mutex, thread::available_parallelism};

const GATHER_CHUNK: usize = 512;
const REDUCE_CHUNK: usize = 64;
/// The items that a thread takes at a time in the setup of a model.
pub(crate) const SETUP_CHUNK: usize = 1024;
/// The fewest items whose setup is worth starting threads for.
const SETUP_THREADED: usize = 8 * SETUP_CHUNK;

/// The threads that the passes of a run of explicit dynamics are computed on.
///
/// The threads are started once and wait between the passes. In a pass they take the chunks of
/// the items from one queue, so that a pass over items of unequal cost still balances. The
/// calling thread takes chunks too. This is the only type that names the threads, and they end
/// when it is dropped.
pub struct Workers {
    pool: Pool,
}

impl Workers {
    /// The workers of the given number of threads, at least one.
    pub fn new(threads: usize) -> Result<Self, String> {
        Pool::new(threads).map(|pool| Self { pool })
    }
    /// Calls `operation` with the position of the first item and the items of each chunk of
    /// `items`, which has at most `chunk` items.
    pub(crate) fn for_each_chunk<T>(
        &self,
        items: &mut [T],
        chunk: usize,
        operation: impl Fn(usize, &mut [T]) + Sync,
    ) where
        T: Send,
    {
        let _ = self.try_for_each_chunk(items, chunk, |first, items| {
            operation(first, items);
            Ok::<(), Infallible>(())
        });
    }
    /// Calls `operation` like [`for_each_chunk`](Self::for_each_chunk), and returns the error
    /// of the first chunk that has one, whichever thread gets to it first.
    pub(crate) fn try_for_each_chunk<T, E>(
        &self,
        items: &mut [T],
        chunk: usize,
        operation: impl Fn(usize, &mut [T]) -> Result<(), E> + Sync,
    ) -> Result<(), E>
    where
        T: Send,
        E: Send,
    {
        assert!(chunk > 0, "A chunk must have items.");
        let chunks = items.len().div_ceil(chunk);
        let queue = Mutex::new(items.chunks_mut(chunk).enumerate());
        let failure = Mutex::new(None::<(usize, E)>);
        let work = || {
            loop {
                let next = queue.lock().expect("the chunks").next();
                let Some((index, items)) = next else { break };
                if let Err(error) = operation(index * chunk, items) {
                    let mut failure = failure.lock().expect("the failure");
                    if failure.as_ref().is_none_or(|(first, _)| index < *first) {
                        *failure = Some((index, error));
                    }
                }
            }
        };
        if chunks > 1 {
            self.pool.run(&work)
        } else {
            work()
        }
        match failure.into_inner().expect("the failure") {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }
}

/// The workers that the setup of a block of `items` items is done on: as many threads as are
/// available if there are enough items to be worth starting them, and otherwise, or if they
/// cannot be started, the calling thread alone.
#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn setup_workers(items: usize) -> Workers {
    let threads = if items < SETUP_THREADED {
        1
    } else {
        available_parallelism().map_or(1, usize::from)
    };
    Workers::new(threads)
        .or_else(|_| Workers::new(1))
        .expect("the calling thread")
}

/// What `value` gives for each of `items` items, in their order, computed on the workers.
#[cfg_attr(not(feature = "fem"), allow(dead_code))]
pub(crate) fn collect_items<T>(
    workers: &Workers,
    items: usize,
    value: impl Fn(usize) -> T + Sync,
) -> Vec<T>
where
    T: Send,
{
    let mut collected = Vec::with_capacity(items);
    workers.for_each_chunk(
        &mut collected.spare_capacity_mut()[..items],
        SETUP_CHUNK,
        |first, slots| {
            slots.iter_mut().enumerate().for_each(|(offset, slot)| {
                slot.write(value(first + offset));
            })
        },
    );
    // SAFETY: the chunks cover the first `items` slots and each of them was written, as a
    // panic of any thread is passed on by `for_each_chunk` before this is reached.
    unsafe { collected.set_len(items) };
    collected
}

/// Combines what `value` gives for each of `items` items, on the workers if there are any, and
/// returns the error of the first item that has one.
///
/// The workers combine the items of a chunk in order, and then the chunks in order, so the
/// result is that without workers if `combine` is associative and `initial` is its identity.
pub(crate) fn reduce_items<T, E>(
    workers: Option<&Workers>,
    items: usize,
    initial: T,
    value: impl Fn(usize) -> Result<T, E> + Sync,
    combine: impl Fn(T, T) -> T + Sync,
) -> Result<T, E>
where
    T: Copy + Send + Sync,
    E: Send,
{
    let reduce = |mut range: Range<usize>| {
        range.try_fold(initial, |total, item| Ok(combine(total, value(item)?)))
    };
    let Some(workers) = workers else {
        return reduce(0..items);
    };
    let mut totals = vec![initial; items.div_ceil(REDUCE_CHUNK)];
    workers.try_for_each_chunk(&mut totals, 1, |chunk, total| {
        let first = chunk * REDUCE_CHUNK;
        total[0] = reduce(first..items.min(first + REDUCE_CHUNK))?;
        Ok(())
    })?;
    Ok(totals.into_iter().fold(initial, &combine))
}

/// For each node, the items that contribute to it, and the position of the node among the nodes
/// of each.
///
/// It depends only on the nodes of the items, so it serves everything that is assembled over
/// them, and is built once for a run.
pub struct ItemIndex {
    offsets: Vec<usize>,
    contributions: Vec<(usize, usize)>,
}

impl ItemIndex {
    /// The index of the items, with the contributions to a node in the order of the items.
    pub fn new(items: &(impl Items + ?Sized)) -> Self {
        let number_of_items = items.number_of_items();
        let nodes = (0..number_of_items)
            .flat_map(|item| items.nodes_of(item))
            .max()
            .map_or(0, |&node| node + 1);
        let mut offsets = vec![0; nodes + 1];
        (0..number_of_items)
            .flat_map(|item| items.nodes_of(item))
            .for_each(|&node| offsets[node + 1] += 1);
        (0..nodes).for_each(|node| offsets[node + 1] += offsets[node]);
        let mut next = offsets.clone();
        let mut contributions = vec![(0, 0); offsets[nodes]];
        (0..number_of_items).for_each(|item| {
            items
                .nodes_of(item)
                .iter()
                .enumerate()
                .for_each(|(local, &node)| {
                    contributions[next[node]] = (item, local);
                    next[node] += 1;
                })
        });
        Self {
            offsets,
            contributions,
        }
    }
    /// The number of nodes up to the last node that an item has.
    pub fn number_of_nodes(&self) -> usize {
        self.offsets.len() - 1
    }
    /// The items that contribute to a node, and its position among the nodes of each.
    pub fn contributions(&self, node: usize) -> &[(usize, usize)] {
        &self.contributions[self.offsets[node]..self.offsets[node + 1]]
    }
    /// Calls `add` with the target of each node and each contribution to it, in the order of the
    /// items, so that a sum is that of adding the contributions item by item.
    ///
    /// Each target is only ever touched by one thread, so there is nothing to synchronize.
    pub fn gather<T>(
        &self,
        workers: &Workers,
        targets: &mut [T],
        add: impl Fn(&mut T, usize, usize) + Sync,
    ) where
        T: Send,
    {
        workers.for_each_chunk(
            &mut targets[..self.number_of_nodes()],
            GATHER_CHUNK,
            |first, targets| {
                targets.iter_mut().enumerate().for_each(|(index, target)| {
                    self.contributions(first + index)
                        .iter()
                        .for_each(|&(item, local)| add(target, item, local))
                })
            },
        )
    }
}
