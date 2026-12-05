//! Zero-dependency deterministic scoped work-stealing parallelism for `jsc-link`.
//!
//! Respects `RCGJS_THREADS=<n>` (`1` forces sequential execution). Every combinator preserves
//! exact input order and requires zero `unsafe` code.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Effective worker thread count for `jsc-link` parallel passes.
///
/// Honors `RCGJS_THREADS=<n>` when set to a positive integer; otherwise defaults to
/// [`std::thread::available_parallelism`] (falling back to `1`).
pub(crate) fn num_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        if let Ok(raw) = std::env::var("RCGJS_THREADS") {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                if parsed >= 1 {
                    return parsed;
                }
            }
        }
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    })
}

/// Stack size for parallel worker threads (8 MiB, matching the typical main-thread stack limit on
/// macOS/Linux so multi-threaded linking never has less stack headroom than `RCGJS_THREADS=1`).
const WORKER_STACK_SIZE: usize = 8 * 1024 * 1024;

/// Applies `f` to every element of `items` in parallel using dynamic work-stealing and returns
/// results in the exact input index order.
pub(crate) fn map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = items.len();
    let workers = num_threads().min(n);
    if workers <= 1 {
        return items.iter().map(&f).collect();
    }
    let next = AtomicUsize::new(0);
    let f = &f;
    let buckets: Vec<Vec<(usize, R)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                std::thread::Builder::new()
                    .stack_size(WORKER_STACK_SIZE)
                    .spawn_scoped(scope, || {
                        let mut local = Vec::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= n {
                                break;
                            }
                            local.push((idx, f(&items[idx])));
                        }
                        local
                    })
                    .expect("spawn jsc-link worker thread")
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("worker thread panicked"))
            .collect()
    });
    reassemble(n, buckets)
}

/// Applies `f` to every owned element of `items` in parallel using dynamic work-stealing and
/// returns results in the exact input index order without cloning inputs.
pub(crate) fn map_owned<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    let n = items.len();
    let workers = num_threads().min(n);
    if workers <= 1 {
        return items.into_iter().map(&f).collect();
    }
    let slots: Vec<std::sync::Mutex<Option<T>>> = items
        .into_iter()
        .map(|item| std::sync::Mutex::new(Some(item)))
        .collect();
    let next = AtomicUsize::new(0);
    let f = &f;
    let buckets: Vec<Vec<(usize, R)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                std::thread::Builder::new()
                    .stack_size(WORKER_STACK_SIZE)
                    .spawn_scoped(scope, || {
                        let mut local = Vec::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= n {
                                break;
                            }
                            let item = slots[idx]
                                .lock()
                                .expect("slot lock poisoned")
                                .take()
                                .expect("each index is claimed at most once");
                            local.push((idx, f(item)));
                        }
                        local
                    })
                    .expect("spawn jsc-link worker thread")
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("worker thread panicked"))
            .collect()
    });
    reassemble(n, buckets)
}

/// Applies `f` in-place to every element of `items` in parallel using safe scoped work-stealing
/// over disjoint mutable chunks (respecting `RCGJS_THREADS`).
pub(crate) fn for_each_mut<T: Send>(items: &mut [T], f: impl Fn(&mut T) + Sync) {
    let n = items.len();
    let workers = num_threads().min(n);
    if workers <= 1 {
        for item in items {
            f(item);
        }
        return;
    }
    let n_chunks = (workers * 8).clamp(1, n);
    let chunk_size = n.div_ceil(n_chunks).max(1);
    let slots: Vec<std::sync::Mutex<Option<&mut [T]>>> = items
        .chunks_mut(chunk_size)
        .map(|chunk| std::sync::Mutex::new(Some(chunk)))
        .collect();
    let next = AtomicUsize::new(0);
    let total = slots.len();
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                std::thread::Builder::new()
                    .stack_size(WORKER_STACK_SIZE)
                    .spawn_scoped(scope, || loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        let chunk = slots[idx]
                            .lock()
                            .expect("chunk slot lock poisoned")
                            .take()
                            .expect("each chunk is claimed at most once");
                        for item in chunk {
                            f(item);
                        }
                    })
                    .expect("spawn jsc-link worker thread")
            })
            .collect();
        for handle in handles {
            handle.join().expect("worker thread panicked");
        }
    });
}

fn reassemble<R>(n: usize, buckets: Vec<Vec<(usize, R)>>) -> Vec<R> {
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
    for bucket in buckets {
        for (idx, value) in bucket {
            out[idx] = Some(value);
        }
    }
    out.into_iter()
        .map(|slot| slot.expect("every input index produced a result"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_preserves_exact_order() {
        let input: Vec<usize> = (0..128).collect();
        let output = map(&input, |&x| x * x + 1);
        let expected: Vec<usize> = input.iter().map(|&x| x * x + 1).collect();
        assert_eq!(output, expected);
    }

    #[test]
    fn map_owned_preserves_exact_order() {
        let input: Vec<String> = (0..64).map(|i| format!("item-{i}")).collect();
        let output = map_owned(input.clone(), |s| s.len());
        let expected: Vec<usize> = input.iter().map(String::len).collect();
        assert_eq!(output, expected);
    }

    #[test]
    fn empty_and_singleton_inputs_work() {
        assert!(map::<i32, i32>(&[], |&x| x).is_empty());
        assert_eq!(map(&[42], |&x| x + 1), vec![43]);
        assert!(map_owned::<i32, i32>(Vec::new(), |x| x).is_empty());
        assert_eq!(map_owned(vec![42], |x| x + 1), vec![43]);

        let mut empty: Vec<i32> = Vec::new();
        for_each_mut(&mut empty, |x| *x += 1);
        assert!(empty.is_empty());

        let mut single = vec![42];
        for_each_mut(&mut single, |x| *x += 1);
        assert_eq!(single, vec![43]);
    }

    #[test]
    fn for_each_mut_updates_every_element_in_place() {
        let mut values: Vec<usize> = (0..128).collect();
        for_each_mut(&mut values, |x| *x = *x * 3 + 7);
        let expected: Vec<usize> = (0..128).map(|x| x * 3 + 7).collect();
        assert_eq!(values, expected);
    }
}
